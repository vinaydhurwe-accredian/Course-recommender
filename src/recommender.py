"""Rule-based ProgramMatch AI Recommendation Engine.

Implements:
1. Config-driven derived student fields (function, seniority_level, highest_completed_level,
   known_domains, known_tracks, known_skills, qualification_ordinal).
2. Hard eligibility gates (run before scoring, with per-program removal reasons).
3. Config-driven 5-factor scoring (Function fit 30, Complement & novelty 25,
   Seniority & experience band 20, Level step 15, Goal & industry 10 with proportional
   redistribution when goal_text is empty).
4. Post-scoring re-ranking (one program per program_family_id with institute alternatives,
   career_track diversity cap <= 2 in top 3, deterministic tiebreak, minimum score threshold).
5. Strictly template-based reasons (no free-text claims) and PII-free JSONL audit logging.
"""
from __future__ import annotations

import logging
import re
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
import pandas as pd

from config import RECOMMENDATION_CONFIG
from src.config_loader import get_config_versions, load_all_configs
from src.data_loader import (
    parse_enrollment_status_and_pct,
    parse_multi_value_field,
    parse_normalized_skills,
    standardize_program_code,
)
from src.recommendation_logger import (
    build_recommendation_log_entry,
    log_recommendation_event,
    safe_student_identifier,
)

logger = logging.getLogger(__name__)

TOKEN_STOPWORDS: Set[str] = {
    "a", "an", "and", "are", "as", "at", "be", "by", "for", "from", "in", "into",
    "is", "it", "its", "of", "on", "or", "the", "to", "with", "using", "via",
    "program", "programme", "course", "executive", "certificate", "certification",
    "tools", "skills", "leading", "lead", "business", "management",
}

INDUSTRY_SYNONYMS: Dict[str, Set[str]] = {
    "bfsi": {"bfsi", "banking", "financial", "finance", "fintech", "insurance"},
    "it": {"it", "ites", "technology", "software", "tech"},
    "healthcare": {"healthcare", "pharma", "pharmaceuticals", "medical"},
    "pharmaceuticals": {"pharma", "pharmaceuticals", "healthcare"},
    "retail": {"retail", "fmcg", "consumer", "ecommerce", "e-commerce"},
    "fmcg": {"fmcg", "retail", "consumer"},
    "e-commerce": {"ecommerce", "e-commerce", "retail", "consumer"},
    "telecommunications": {"telecom", "telecommunications"},
    "consulting": {"consulting", "consultancy"},
    "manufacturing": {"manufacturing", "engineering", "industrial"},
    "automotive": {"automotive", "manufacturing", "engineering"},
    "logistics": {"logistics", "supply", "chain", "shipping"},
    "infrastructure": {"infrastructure", "construction", "engineering"},
    "energy": {"energy", "manufacturing", "infrastructure"},
}

FAMILY_LABEL_OVERRIDES: Dict[str, str] = {
    "FAM_CHRO": "CHRO",
    "FAM_CFO": "CFO",
    "FAM_COO": "COO",
    "FAM_CTO": "CTO",
    "FAM_IIM_TRICHY_CTO": "CTO (IIM Trichy)",
    "FAM_CDAIO": "CDAIO",
    "FAM_CEO": "CEO",
    "FAM_GSLP": "GSLP",
    "FAM_GSMP": "GSMP",
    "FAM_SMP": "SMP",
    "FAM_EPSL": "Strategy & Leadership (S&L)",
    "FAM_EPSLIAI": "Strategy, Leadership & Innovation in AI",
    "FAM_PGDM": "PGDMEx",
    "FAM_DESIGN_THINKING": "Design Thinking & Innovation",
    "FAM_EPLAI": "Leadership with AI (EPLAI)",
    "FAM_Leadership_with_Ai": "Leadership with AI",
    "FAM_AI_LEADERS": "AI for Leaders",
    "FAM_AI_FOR_LEADERS": "AI for Leaders",
    "FAM_EPGAAI": "Generative & Agentic AI for Leaders",
    "FAM_EPGAIL": "Generative AI for Leaders",
    "FAM_GENAI_LEADERS": "Generative AI for Leaders",
    "FAM_DHRL": "Digital HR Leadership",
    "FAM_SHRL": "Strategic HR Leadership",
    "FAM_SPM": "Strategic Project Management",
    "FAM_SPML": "Strategic Project Management & Leadership",
    "FAM_EPPMT": "Project Management",
    "FAM_FBM": "Family Business Management",
    "FAM_TLI": "Technology Leadership & Innovation",
}

QUALIFICATION_LABELS: Dict[int, str] = {
    1: "Diploma",
    2: "Graduate",
    3: "Postgraduate",
    4: "Doctorate",
}

AI_L2_CLUSTER: Set[str] = {
    "FAM_EPLAI",
    "FAM_EPGAIL",
    "FAM_EPGAAI",
}

SPECIALIST_TARGET_FUNCTIONS: Set[str] = {
    "hr",
    "finance",
    "operations",
    "project_mgmt",
}

PGDM_REDUNDANT_COMPLETED_FAMILIES: Set[str] = {
    "FAM_SMP",
    "FAM_GSLP",
    "FAM_GSMP",
}


# ==============================================================================
# TEXT & KEYWORD HELPERS
# ==============================================================================


def _clean_opt_str(val: Any) -> Optional[str]:
    if val is None or (not isinstance(val, (list, dict)) and pd.isna(val)):
        return None
    text = str(val).strip()
    if not text or text.lower() in {"nan", "none", "null", "<na>"}:
        return None
    return text


def _keyword_matches(text_lower: str, keyword: str) -> bool:
    """Match a keyword/phrase against lowercased text using alphanumeric boundaries."""
    kw = keyword.strip().lower()
    if not kw:
        return False
    pattern = r"(?<![a-z0-9])" + re.escape(kw) + r"(?![a-z0-9])"
    return re.search(pattern, text_lower) is not None


def tokenize_for_overlap(text: Any) -> Set[str]:
    """Tokenize free text into lowercased alphanumeric tokens for overlap scoring."""
    raw = _clean_opt_str(text)
    if not raw:
        return set()
    cleaned = raw.lower().replace("e-commerce", "ecommerce").replace("ai/ml", "ai ml")
    words = re.findall(r"[a-z0-9]+", cleaned)
    return {w for w in words if len(w) >= 2 and w not in TOKEN_STOPWORDS}


def normalize_skill_tokens(skills_list: List[str]) -> Set[str]:
    """Flatten normalized skill strings into a set of lowercased tokens."""
    tokens: Set[str] = set()
    for skill in skills_list:
        tokens.update(tokenize_for_overlap(skill))
    return tokens


def format_family_label(family_id: str) -> str:
    """Convert a program_family_id like 'FAM_CHRO' into a clean display label like 'CHRO'."""
    if family_id in FAMILY_LABEL_OVERRIDES:
        return FAMILY_LABEL_OVERRIDES[family_id]
    cleaned = re.sub(r"^FAM_", "", str(family_id).strip(), flags=re.IGNORECASE)
    return cleaned.replace("_", " ").strip() or str(family_id)


def _normalize_institute_name(institute: Any) -> str:
    """Normalize minor spelling variants in institute names for clean display."""
    raw = _clean_opt_str(institute) or "Unknown Institute"
    fixes = {
        "IIM Vishakpatnam": "IIM Visakhapatnam",
        "IIM-TRICHY": "IIM Trichy",
    }
    return fixes.get(raw, raw)


# ==============================================================================
# DERIVED STUDENT FIELDS (CONFIG-DRIVEN)
# ==============================================================================


def derive_student_function(
    designation: Optional[str],
    designation_cfg: Optional[Dict[str, Any]] = None,
    current_industry: Optional[str] = None,
) -> str:
    """Map student designation keywords to a canonical function using fixed priority order,
    with industry-aware conditional rules (e.g. R&D -> technology only when designation has
    tech/AI/software keywords or current_industry is IT/Telecommunications/E-commerce)."""
    cfg = designation_cfg or load_all_configs()["designation_map"]
    text = _clean_opt_str(designation)
    if not text:
        return "unknown"

    text_lower = text.lower()
    industry_norm = (_clean_opt_str(current_industry) or "").lower()
    priority: List[str] = cfg.get("function_priority", [])
    kw_map: Dict[str, List[str]] = cfg.get("function_keywords", {})
    conditional_rules: List[Dict[str, Any]] = cfg.get("conditional_function_rules", []) or []

    def _eval_conditional_rules() -> Optional[str]:
        for rule in conditional_rules:
            rule_kws = [str(k) for k in (rule.get("keywords") or [])]
            if any(_keyword_matches(text_lower, kw) for kw in rule_kws):
                tech_kws = [str(k) for k in (rule.get("tech_designation_keywords") or [])]
                tech_inds = {str(ind).strip().lower() for ind in (rule.get("tech_industries") or [])}
                has_tech_kw = any(_keyword_matches(text_lower, tk) for tk in tech_kws)
                has_tech_ind = bool(industry_norm and industry_norm in tech_inds)
                if has_tech_kw or has_tech_ind:
                    return str(rule.get("tech_function", "technology"))
                return str(rule.get("fallback_function", "general_mgmt"))
        return None

    conditional_checked = False
    for func_name in priority:
        # Evaluate industry-aware conditional rules right before technology/general_mgmt
        if not conditional_checked and func_name in {"technology", "general_mgmt"}:
            conditional_checked = True
            cond_match = _eval_conditional_rules()
            if cond_match:
                return cond_match

        keywords = kw_map.get(func_name, [])
        for kw in keywords:
            if _keyword_matches(text_lower, str(kw)):
                return func_name

    if not conditional_checked:
        cond_match = _eval_conditional_rules()
        if cond_match:
            return cond_match

    return "unknown"


def derive_student_seniority_details(
    designation: Optional[str],
    experience_years: Optional[float],
    designation_cfg: Optional[Dict[str, Any]] = None,
) -> Tuple[int, Optional[int], Optional[int], str]:
    """Derive seniority_level (1-5) from designation keywords, capped by experience_years,
    and promoted to configured floor (default 3) with seniority_confidence='low' when
    experience_years >= 10 and designation-derived level <= 2.

    Returns (final_seniority_level, title_seniority_level, experience_cap, seniority_confidence).
    """
    cfg = designation_cfg or load_all_configs()["designation_map"]
    sen_rules = cfg.get("seniority_rules", {})
    explicit_phrases: List[Dict[str, Any]] = sen_rules.get("explicit_phrases", [])
    level_keywords: Dict[str, List[str]] = sen_rules.get("level_keywords", {})
    exp_caps: List[Dict[str, Any]] = cfg.get("experience_caps", [])
    exp_floor_cfg: Dict[str, Any] = cfg.get("seniority_experience_floor", {})

    title_level: Optional[int] = None
    text = _clean_opt_str(designation)
    if text:
        text_lower = text.lower()
        # 1. Check explicit compound phrases first (longest phrase first to avoid partial shadowing)
        sorted_phrases = sorted(
            explicit_phrases, key=lambda x: len(str(x.get("phrase", ""))), reverse=True
        )
        matched_explicit_levels: List[int] = []
        masked_text = text_lower
        for item in sorted_phrases:
            phrase = str(item.get("phrase", "")).strip().lower()
            if phrase and _keyword_matches(masked_text, phrase):
                matched_explicit_levels.append(int(item["level"]))
                pattern = r"(?<![a-z0-9])" + re.escape(phrase) + r"(?![a-z0-9])"
                masked_text = re.sub(pattern, " ", masked_text)

        # 2. General C-suite pattern ('Chief ... Officer') maps to level 5
        matched_kw_levels: List[int] = []
        if re.search(r"(?<![a-z0-9])chief(?![a-z0-9]).*(?<![a-z0-9])officer(?![a-z0-9])", masked_text):
            matched_kw_levels.append(5)

        # 3. Check individual level keywords on remaining unmasked text (5 down to 1)
        for lvl in (5, 4, 3, 2, 1):
            for kw in level_keywords.get(str(lvl), []):
                if _keyword_matches(masked_text, str(kw)):
                    matched_kw_levels.append(lvl)
                    break

        all_matched = matched_explicit_levels + matched_kw_levels
        if all_matched:
            title_level = max(all_matched)

    # Experience cap
    exp_cap: Optional[int] = None
    if experience_years is not None:
        sorted_caps = sorted(exp_caps, key=lambda c: float(c["max_experience_exclusive"]))
        for cap_rule in sorted_caps:
            if experience_years < float(cap_rule["max_experience_exclusive"]):
                exp_cap = int(cap_rule["max_seniority_level"])
                break

    seniority_confidence = "high"
    if title_level is None:
        seniority_confidence = "low"
        if experience_years is not None:
            if experience_years < 4.0:
                base_level = 1
            elif experience_years < 8.0:
                base_level = 2
            elif experience_years < 12.0:
                base_level = 3
            else:
                base_level = 4
        else:
            base_level = 2
    else:
        base_level = title_level

    final_level = min(base_level, exp_cap) if exp_cap is not None else base_level

    # Experience floor promotion: e.g. experience_years >= 8 and title_level <= 2 -> seniority_level = 3, confidence = medium
    if exp_floor_cfg and experience_years is not None and title_level is not None:
        min_exp_promote = float(exp_floor_cfg.get("min_experience_years", 8.0))
        max_title_promote = int(exp_floor_cfg.get("max_title_level", 2))
        promoted_level = int(exp_floor_cfg.get("promoted_seniority_level", 3))
        promoted_conf = str(exp_floor_cfg.get("promoted_confidence", "medium"))
        if experience_years >= min_exp_promote and title_level <= max_title_promote:
            final_level = max(final_level, promoted_level)
            seniority_confidence = promoted_conf

    final_level = max(1, min(5, int(final_level)))
    return final_level, title_level, exp_cap, seniority_confidence


def derive_student_seniority(
    designation: Optional[str],
    experience_years: Optional[float],
    designation_cfg: Optional[Dict[str, Any]] = None,
) -> Tuple[int, Optional[int], Optional[int]]:
    """Derive seniority_level (1-5) from designation keywords and experience rules.

    Returns (final_seniority_level, title_seniority_level, experience_cap).
    """
    final_level, title_level, exp_cap, _ = derive_student_seniority_details(
        designation, experience_years, designation_cfg
    )
    return final_level, title_level, exp_cap


def parse_qualification_ordinal(
    text: Any,
    designation_cfg: Optional[Dict[str, Any]] = None,
    mode: str = "max",
) -> Optional[int]:
    """Parse qualification text into ordinal (1 Diploma, 2 Graduate, 3 Postgraduate, 4 Doctorate).

    mode='max': highest qualification achieved (for student profile).
    mode='min': lowest acceptable qualification (for program qualification_level_min,
                e.g. 'Graduate or Postgraduate' -> 2).
    Returns None if blank or unparseable.
    """
    raw = _clean_opt_str(text)
    if not raw:
        return None
    cfg = designation_cfg or load_all_configs()["designation_map"]
    qual_map: Dict[str, List[str]] = cfg.get("qualification_ordinals", {})

    work_text = raw.lower()
    matched_ordinals: List[int] = []

    # Check highest ordinal first and mask multi-word PG phrases so 'post graduate' doesn't match 'graduate'
    for ordinal in (4, 3, 2, 1):
        keywords = qual_map.get(str(ordinal), [])
        # Sort longest keywords first so 'post graduate' matches before 'graduate'
        for kw in sorted(keywords, key=lambda s: len(str(s)), reverse=True):
            kw_str = str(kw).strip().lower()
            if _keyword_matches(work_text, kw_str):
                matched_ordinals.append(ordinal)
                if ordinal == 3 and ("post" in kw_str or "pg" in kw_str):
                    pattern = r"(?<![a-z0-9])" + re.escape(kw_str) + r"(?![a-z0-9])"
                    work_text = re.sub(pattern, " ", work_text)
                break

    if not matched_ordinals:
        return None
    return min(matched_ordinals) if mode == "min" else max(matched_ordinals)


def _lookup_program_in_catalog(
    programs_df: pd.DataFrame,
    program_code: Optional[str] = None,
    program_name: Optional[str] = None,
) -> Optional[pd.Series]:
    """Find a program row in programs_df by code first, falling back to exact/normalized name."""
    if programs_df.empty:
        return None

    clean_code = standardize_program_code(program_code)
    if clean_code and "program_code" in programs_df.columns:
        matched = programs_df[
            programs_df["program_code"].apply(standardize_program_code) == clean_code
        ]
        if not matched.empty:
            return matched.iloc[0]

    clean_name = _clean_opt_str(program_name)
    if clean_name and "program_name" in programs_df.columns:
        target_lower = clean_name.lower()
        matched = programs_df[
            programs_df["program_name"].fillna("").astype(str).str.strip().str.lower() == target_lower
        ]
        if not matched.empty:
            return matched.iloc[0]

    return None


def extract_student_profile(
    student_record: Any,
    programs_df: pd.DataFrame,
    configs: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Extract raw and derived student fields using versioned YAML configs."""
    cfgs = configs or load_all_configs()
    desig_cfg = cfgs["designation_map"]
    weights_cfg = cfgs["weights"]
    in_progress_completed_pct = float(
        weights_cfg.get("scoring", {}).get("in_progress_completed_pct", 80.0)
    )

    rec_dict = student_record.to_dict() if isinstance(student_record, pd.Series) else dict(student_record)

    raw_student_id = _clean_opt_str(rec_dict.get("student_id"))
    raw_email = _clean_opt_str(rec_dict.get("email"))
    student_id = safe_student_identifier(raw_student_id, raw_email)

    designation = _clean_opt_str(rec_dict.get("designation"))
    current_industry = _clean_opt_str(rec_dict.get("current_industry"))
    previous_industry = _clean_opt_str(rec_dict.get("previous_industry"))
    qualification = _clean_opt_str(rec_dict.get("qualification"))
    degree_name = _clean_opt_str(rec_dict.get("degree_name"))
    working_status = _clean_opt_str(rec_dict.get("working_status"))
    goal_text = _clean_opt_str(rec_dict.get("goal_text"))

    exp_val = rec_dict.get("experience_years")
    experience_years: Optional[float] = None
    if exp_val is not None and not pd.isna(exp_val):
        try:
            experience_years = float(exp_val)
        except (ValueError, TypeError):
            experience_years = None

    # Gather all program history entries (supports single current program or a list of program histories)
    program_entries: List[Dict[str, Any]] = []
    history_list = rec_dict.get("program_history")
    if isinstance(history_list, list) and history_list:
        for item in history_list:
            if isinstance(item, dict):
                st, pct = parse_enrollment_status_and_pct(
                    item.get("enrollment_status") or item.get("status"),
                    item.get("completion_percentage") or item.get("completion_pct"),
                )
                program_entries.append(
                    {
                        "program_code": standardize_program_code(item.get("program_code")),
                        "program_name": _clean_opt_str(item.get("program_name")),
                        "enrollment_status": st,
                        "completion_percentage": pct,
                    }
                )
    else:
        curr_code = standardize_program_code(
            rec_dict.get("current_program_code") or rec_dict.get("program_code")
        )
        curr_name = _clean_opt_str(
            rec_dict.get("current_program_name") or rec_dict.get("program_name")
        )
        st, pct = parse_enrollment_status_and_pct(
            rec_dict.get("enrollment_status") or rec_dict.get("enrolment_status"),
            rec_dict.get("completion_percentage") or rec_dict.get("completion_pct"),
        )
        if curr_code or curr_name:
            program_entries.append(
                {
                    "program_code": curr_code,
                    "program_name": curr_name,
                    "enrollment_status": st,
                    "completion_percentage": pct,
                }
            )

    enrolled_program_codes: Set[str] = set()
    enrolled_family_ids: Set[str] = set()
    completed_programs: List[pd.Series] = []
    current_program: Optional[pd.Series] = None
    primary_program_code: Optional[str] = None
    primary_status: Optional[str] = None
    primary_pct: Optional[float] = None

    for idx, entry in enumerate(program_entries):
        prog_row = _lookup_program_in_catalog(
            programs_df,
            program_code=entry["program_code"],
            program_name=entry["program_name"],
        )
        resolved_code = (
            standardize_program_code(prog_row.get("program_code"))
            if prog_row is not None
            else entry["program_code"]
        )
        if idx == 0:
            current_program = prog_row
            primary_program_code = resolved_code
            primary_status = entry["enrollment_status"]
            primary_pct = entry["completion_percentage"]

        if resolved_code:
            enrolled_program_codes.add(resolved_code)
        if prog_row is not None:
            fam_id = _clean_opt_str(prog_row.get("program_family_id"))
            if fam_id:
                enrolled_family_ids.add(fam_id)
                enrolled_family_ids.add(
                    re.sub(r"^FAM_(?:IIM|IIT|XLRI|SPJAIN)_[A-Z]+_", "FAM_", fam_id)
                )

        # Treat completed OR in_progress >= 80% as completed
        st = entry["enrollment_status"]
        pct = entry["completion_percentage"]
        is_effectively_completed = (st == "completed") or (
            st == "in_progress" and pct is not None and pct >= in_progress_completed_pct
        )
        if is_effectively_completed and prog_row is not None:
            completed_programs.append(prog_row)

    # Derived fields from completed (or >=80% in_progress) programs
    highest_completed_level: Optional[int] = None
    completed_family_ids: Set[str] = set()
    known_domains: Set[str] = set()
    known_tracks: Set[str] = set()
    known_target_functions: Set[str] = set()
    known_skills: List[str] = []
    seen_skills: Set[str] = set()

    for prog in completed_programs:
        fam_id = _clean_opt_str(prog.get("program_family_id"))
        if fam_id:
            completed_family_ids.add(fam_id)
            completed_family_ids.add(
                re.sub(r"^FAM_(?:IIM|IIT|XLRI|SPJAIN)_[A-Z]+_", "FAM_", fam_id)
            )
        lvl = prog.get("level_rank")
        if pd.notna(lvl):
            lvl_int = int(float(lvl))
            highest_completed_level = (
                lvl_int
                if highest_completed_level is None
                else max(highest_completed_level, lvl_int)
            )
        dom = _clean_opt_str(prog.get("domain"))
        if dom:
            known_domains.add(dom.lower())
        trk = _clean_opt_str(prog.get("career_track"))
        if trk:
            known_tracks.add(trk.lower())
        tfn = _clean_opt_str(prog.get("target_function"))
        if tfn:
            known_target_functions.add(tfn.lower())
        for sk in parse_normalized_skills(prog.get("skills_covered")):
            if sk not in seen_skills:
                seen_skills.add(sk)
                known_skills.append(sk)

    known_skill_tokens = normalize_skill_tokens(known_skills)

    # Derived function, seniority_level (with confidence), and qualification ordinal
    student_function = derive_student_function(
        designation, desig_cfg, current_industry=current_industry
    )
    seniority_level, title_seniority_level, exp_cap, seniority_confidence = derive_student_seniority_details(
        designation, experience_years, desig_cfg
    )

    qual_text_combined = " ".join(x for x in (qualification, degree_name) if x)
    qualification_ordinal = parse_qualification_ordinal(
        qual_text_combined, desig_cfg, mode="max"
    )

    # Coverage and active signal counts
    key_signals = [
        current_program is not None,
        qualification_ordinal is not None,
        experience_years is not None,
        designation is not None,
        current_industry is not None,
    ]
    coverage_ratio = round(sum(1 for flag in key_signals if flag) / len(key_signals), 2)

    has_goal_text = bool(goal_text and tokenize_for_overlap(goal_text))
    # 4 core factors (function_fit, complement_and_novelty, seniority_and_experience, level_step)
    core_signal_flags = [
        student_function != "unknown",
        bool(known_tracks or known_skills),
        experience_years is not None or title_seniority_level is not None,
        highest_completed_level is not None,
    ]
    active_signals_count = sum(1 for flag in core_signal_flags if flag)
    if has_goal_text:
        active_signals_count += 1
    active_signals_count = max(1, active_signals_count)

    missing_fields: List[str] = []
    if current_program is None:
        missing_fields.append("current_program_in_catalog")
    if qualification is None:
        missing_fields.append("qualification")
    if experience_years is None:
        missing_fields.append("experience_years")
    if designation is None:
        missing_fields.append("designation")
    if current_industry is None:
        missing_fields.append("current_industry")

    derived_fields_summary = {
        "function": student_function,
        "seniority_level": seniority_level,
        "seniority_confidence": seniority_confidence,
        "title_seniority_level": title_seniority_level,
        "experience_seniority_cap": exp_cap,
        "highest_completed_level": highest_completed_level,
        "qualification_ordinal": qualification_ordinal,
        "known_domains": sorted(known_domains),
        "known_tracks": sorted(known_tracks),
        "known_target_functions": sorted(known_target_functions),
        "known_skills_count": len(known_skills),
        "enrolled_program_codes": sorted(enrolled_program_codes),
        "enrolled_family_ids": sorted(enrolled_family_ids),
        "completed_family_ids": sorted(completed_family_ids),
    }

    return {
        "student_id": student_id,
        "current_program_code": primary_program_code,
        "current_program": current_program,
        "enrollment_status": primary_status,
        "completion_percentage": primary_pct,
        "designation": designation,
        "experience_years": experience_years,
        "current_industry": current_industry,
        "previous_industry": previous_industry,
        "qualification": qualification,
        "degree_name": degree_name,
        "working_status": working_status,
        "goal_text": goal_text,
        "has_goal_text": has_goal_text,
        # Derived fields
        "function": student_function,
        "seniority_level": seniority_level,
        "seniority_confidence": seniority_confidence,
        "title_seniority_level": title_seniority_level,
        "experience_seniority_cap": exp_cap,
        "highest_completed_level": highest_completed_level,
        "qualification_ordinal": qualification_ordinal,
        "known_domains": known_domains,
        "known_tracks": known_tracks,
        "known_target_functions": known_target_functions,
        "known_skills": known_skills,
        "known_skill_tokens": known_skill_tokens,
        "enrolled_program_codes": enrolled_program_codes,
        "enrolled_family_ids": enrolled_family_ids,
        "completed_family_ids": completed_family_ids,
        "derived_fields": derived_fields_summary,
        # Metadata
        "active_signals_count": active_signals_count,
        "signals_summary": f"based on {active_signals_count} signals",
        "coverage_ratio": coverage_ratio,
        "missing_fields": missing_fields,
    }


# ==============================================================================
# ELIGIBILITY GATES (RUN FIRST; REMOVE INELIGIBLE PROGRAMS)
# ==============================================================================


def evaluate_program_eligibility(
    student_profile: Dict[str, Any],
    candidate_row: pd.Series,
    configs: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Tuple[bool, List[Dict[str, Any]], List[str]]:
    """Evaluate all 5 hard eligibility gates for a single candidate program.

    Returns (is_eligible, gate_failures, data_quality_warnings).
    """
    cfgs = configs or load_all_configs()
    weights_cfg = cfgs["weights"]
    desig_cfg = cfgs["designation_map"]
    floor_cfg = weights_cfg.get("experience_floor", {})

    gate_failures: List[Dict[str, Any]] = []
    dq_warnings: List[str] = []

    cand_code = standardize_program_code(candidate_row.get("program_code")) or ""
    cand_family = _clean_opt_str(candidate_row.get("program_family_id")) or ""
    cand_fn = (_clean_opt_str(candidate_row.get("target_function")) or "").lower()
    cand_level = int(float(candidate_row["level_rank"])) if pd.notna(candidate_row.get("level_rank")) else None
    cand_min_sen = (
        int(float(candidate_row["min_seniority_level"]))
        if pd.notna(candidate_row.get("min_seniority_level"))
        else None
    )
    cand_max_sen = (
        int(float(candidate_row["max_seniority_level"]))
        if pd.notna(candidate_row.get("max_seniority_level"))
        else None
    )
    cand_min_exp = (
        float(candidate_row["minimum_experience_years"])
        if pd.notna(candidate_row.get("minimum_experience_years"))
        else None
    )
    cand_qual_raw = _clean_opt_str(candidate_row.get("qualification_level_min"))

    # Gate 1: Completed or enrolled program, same program_family_id, or same-content repeat
    cand_fam_canonical = re.sub(r"^FAM_(?:IIM|IIT|XLRI|SPJAIN)_[A-Z]+_", "FAM_", cand_family)
    enrolled_families = student_profile.get("enrolled_family_ids", set())
    ai_l2_cluster = set(weights_cfg.get("gates", {}).get("ai_l2_cluster") or AI_L2_CLUSTER)
    if cand_code and cand_code in student_profile.get("enrolled_program_codes", set()):
        gate_failures.append(
            {
                "gate": "completed_or_enrolled_program",
                "reason": f"Student already completed or is enrolled in {cand_code}.",
            }
        )
    elif cand_family and (
        cand_family in enrolled_families
        or cand_fam_canonical in enrolled_families
    ):
        gate_failures.append(
            {
                "gate": "same_program_family",
                "reason": f"Program family {cand_family} already completed or enrolled.",
            }
        )
    else:
        cand_track_low = (_clean_opt_str(candidate_row.get("career_track")) or "").lower()
        cand_dom_low = (_clean_opt_str(candidate_row.get("domain")) or "").lower()
        highest_lvl_check = student_profile.get("highest_completed_level")
        enrolled_ai_cluster = enrolled_families & ai_l2_cluster
        if (
            enrolled_ai_cluster
            and (cand_family in ai_l2_cluster or cand_fam_canonical in ai_l2_cluster)
            and cand_level is not None
            and cand_level <= 2
        ):
            gate_failures.append(
                {
                    "gate": "same_content_repeat",
                    "reason": (
                        f"Same-content repeat blocked: student already completed or is enrolled in "
                        f"AI L2 cluster {sorted(enrolled_ai_cluster)}, so level-{cand_level} program "
                        f"{cand_code} ({cand_fam_canonical}) is excluded."
                    ),
                }
            )
        elif (
            cand_track_low in {"technology", "technology_leadership"}
            and cand_track_low in student_profile.get("known_tracks", set())
            and cand_dom_low in student_profile.get("known_domains", set())
            and highest_lvl_check is not None
            and cand_level is not None
            and cand_level <= highest_lvl_check
        ):
            gate_failures.append(
                {
                    "gate": "same_content_repeat",
                    "reason": (
                        f"Same-content repeat blocked: student already completed a {cand_track_low} "
                        f"program in domain '{cand_dom_low}' at level {highest_lvl_check}."
                    ),
                }
            )

    # Gate 2: No level regression (same-function/history downgrade + L3+ L2 block + cross-function regression).
    student_fn = student_profile.get("function", "unknown")
    highest_lvl = student_profile.get("highest_completed_level")
    gates_cfg = weights_cfg.get("gates", {})
    downgrade_tolerance = int(gates_cfg.get("downgrade_tolerance", 1))
    block_l2_for_l3_plus = bool(gates_cfg.get("block_l2_for_l3_plus", True))
    cand_dom_low = (_clean_opt_str(candidate_row.get("domain")) or "").lower()
    cand_dom_norm = cand_dom_low.replace("_", " ")
    known_domains = student_profile.get("known_domains", set())
    known_domains_norm = {d.replace("_", " ") for d in known_domains}
    known_target_fns = student_profile.get("known_target_functions", set())

    same_fn_as_student = (student_fn != "unknown") and (
        cand_fn == student_fn
        or (student_fn == "technology" and cand_fn == "ai")
    )
    same_fn_as_history = bool(cand_fn and cand_fn in known_target_fns)
    same_domain_as_history = bool(
        cand_dom_low and (cand_dom_low in known_domains or cand_dom_norm in known_domains_norm)
    )

    if highest_lvl is not None and cand_level is not None:
        if same_fn_as_student and cand_level < highest_lvl:
            gate_failures.append(
                {
                    "gate": "same_function_downgrade",
                    "reason": (
                        f"Same-function downgrade blocked: {cand_code} is level {cand_level} "
                        f"in {cand_fn}, below student highest completed level {highest_lvl}."
                    ),
                }
            )
        elif (same_fn_as_history or same_domain_as_history) and cand_level < highest_lvl:
            gate_failures.append(
                {
                    "gate": "level_regression",
                    "reason": (
                        f"Level regression blocked: {cand_code} (level {cand_level}) shares "
                        f"function/domain with student history and is below highest completed level {highest_lvl}."
                    ),
                }
            )
        elif block_l2_for_l3_plus and highest_lvl >= 3 and cand_level <= 2:
            gate_failures.append(
                {
                    "gate": "level_regression",
                    "reason": (
                        f"Level regression blocked: {cand_code} is level {cand_level} (<= 2), "
                        f"excluded for students with highest completed level {highest_lvl} (>= 3)."
                    ),
                }
            )
        elif (highest_lvl - cand_level) > downgrade_tolerance:
            gate_failures.append(
                {
                    "gate": "level_regression",
                    "reason": (
                        f"Level regression blocked: {cand_code} is level {cand_level}, "
                        f"more than {downgrade_tolerance} level(s) below student "
                        f"highest completed level {highest_lvl}."
                    ),
                }
            )

    # Gate 3: Seniority band [min_seniority_level, max_seniority_level]
    student_sen = student_profile.get("seniority_level")
    if student_sen is not None:
        if cand_min_sen is not None and student_sen < cand_min_sen:
            gate_failures.append(
                {
                    "gate": "seniority_below_min",
                    "reason": (
                        f"Student seniority ({student_sen}) is below program "
                        f"min_seniority_level ({cand_min_sen})."
                    ),
                }
            )
        if cand_max_sen is not None and student_sen > cand_max_sen:
            gate_failures.append(
                {
                    "gate": "seniority_above_max",
                    "reason": (
                        f"Student seniority ({student_sen}) exceeds program "
                        f"max_seniority_level ({cand_max_sen})."
                    ),
                }
            )

    # Gate 4: Experience floor (<5 years: no executive programs) and minimum_experience_years
    exp_years = student_profile.get("experience_years")
    min_exec_years = float(floor_cfg.get("min_years_for_executive", 5.0))
    exec_min_lvl = int(floor_cfg.get("executive_min_level_rank", 3))
    exec_min_sen = int(floor_cfg.get("executive_min_seniority_level", 3))

    if exp_years is None:
        dq_warnings.append(
            f"Student '{student_profile['student_id']}' has blank experience_years; experience gate skipped for {cand_code}."
        )
    else:
        if cand_min_exp is None:
            dq_warnings.append(
                f"Program '{cand_code}' has blank minimum_experience_years; minimum experience check skipped."
            )
        elif exp_years < cand_min_exp:
            gate_failures.append(
                {
                    "gate": "below_minimum_experience",
                    "reason": (
                        f"Student experience ({exp_years:g} yrs) is below program "
                        f"minimum_experience_years ({cand_min_exp:g} yrs)."
                    ),
                }
            )

        is_executive_program = (
            (cand_level is not None and cand_level >= exec_min_lvl)
            or (cand_min_sen is not None and cand_min_sen >= exec_min_sen)
        )
        if exp_years < min_exec_years and is_executive_program:
            gate_failures.append(
                {
                    "gate": "experience_floor_executive",
                    "reason": (
                        f"Experience floor: student has {exp_years:g} yrs (< {min_exec_years:g} yrs) "
                        f"and is ineligible for executive program {cand_code} (level {cand_level})."
                    ),
                }
            )

    # Gate 5: Qualification ordinal vs qualification_level_min
    if not cand_qual_raw:
        dq_warnings.append(
            f"Program '{cand_code}' has blank qualification_level_min; qualification gate skipped."
        )
    else:
        req_qual_ord = parse_qualification_ordinal(cand_qual_raw, desig_cfg, mode="min")
        if req_qual_ord is None:
            dq_warnings.append(
                f"Program '{cand_code}' has unparseable qualification_level_min ({cand_qual_raw!r}); qualification gate skipped."
            )
        else:
            student_qual_ord = student_profile.get("qualification_ordinal")
            if student_qual_ord is None:
                dq_warnings.append(
                    f"Student '{student_profile['student_id']}' has blank/unparseable qualification; qualification gate skipped for {cand_code}."
                )
            elif student_qual_ord < req_qual_ord:
                gate_failures.append(
                    {
                        "gate": "below_qualification_min",
                        "reason": (
                            f"Student qualification ({QUALIFICATION_LABELS.get(student_qual_ord, student_qual_ord)}) "
                            f"is below program requirement ({QUALIFICATION_LABELS.get(req_qual_ord, req_qual_ord)})."
                        ),
                    }
                )

    # Gate 6: Redundant MBA/PGDM check (existing MBA/PGDM degree, completed senior exec GM program at L4+, or PhD at L4+)
    if cand_fam_canonical == "FAM_PGDM":
        qual_deg_text = " ".join(
            x
            for x in (
                student_profile.get("qualification"),
                student_profile.get("degree_name"),
            )
            if x
        )
        qual_deg_lower = qual_deg_text.lower()
        matched_deg = None
        for deg_kw in ("mba", "pgdm"):
            if _keyword_matches(qual_deg_lower, deg_kw):
                matched_deg = deg_kw.upper()
                break

        completed_fams = student_profile.get("completed_family_ids", set())
        pgdm_redundant_fams = set(
            gates_cfg.get("pgdm_redundant_completed_families")
            or PGDM_REDUNDANT_COMPLETED_FAMILIES
        )
        matched_exec_fams = sorted(completed_fams & pgdm_redundant_fams)
        stu_qual_ord_g6 = student_profile.get("qualification_ordinal")

        if matched_deg:
            gate_failures.append(
                {
                    "gate": "redundant_mba_pgdm",
                    "reason": (
                        f"Redundant MBA/PGDM blocked: student already holds '{matched_deg}' "
                        f"so {cand_code} (FAM_PGDM) is excluded."
                    ),
                }
            )
        elif highest_lvl is not None and highest_lvl >= 4 and matched_exec_fams:
            gate_failures.append(
                {
                    "gate": "redundant_mba_pgdm",
                    "reason": (
                        f"Redundant MBA/PGDM blocked: student already completed senior executive "
                        f"family {matched_exec_fams} at level {highest_lvl}, so {cand_code} (FAM_PGDM) is excluded."
                    ),
                }
            )
        elif highest_lvl is not None and highest_lvl >= 4 and stu_qual_ord_g6 == 4:
            gate_failures.append(
                {
                    "gate": "redundant_mba_pgdm",
                    "reason": (
                        f"Redundant MBA/PGDM blocked: student holds a Doctorate (PhD) and already "
                        f"completed level {highest_lvl}, so {cand_code} (FAM_PGDM) is excluded."
                    ),
                }
            )

    # Gate 7: Niche audience fit (config-driven, e.g. FAM_FBM restricted to founders/promoters/owners/MDs)
    niche_gates = gates_cfg.get("niche_family_gates", {}) or {}
    if cand_fam_canonical in niche_gates:
        allowed_kws = [str(kw).strip().lower() for kw in (niche_gates.get(cand_fam_canonical) or []) if str(kw).strip()]
        if allowed_kws:
            audience_text = " ".join(
                x
                for x in (
                    student_profile.get("designation"),
                    student_profile.get("goal_text"),
                )
                if x
            ).lower()
            if not any(_keyword_matches(audience_text, kw) for kw in allowed_kws):
                gate_failures.append(
                    {
                        "gate": "niche_audience_mismatch",
                        "reason": (
                            f"Niche audience gate: {cand_code} ({cand_fam_canonical}) is restricted to "
                            f"designations matching {allowed_kws[:5]} "
                            f"(student: {student_profile.get('designation')!r})."
                        ),
                    }
                )

    # Gate 8: Unrelated specialist-track mismatch (blocks specialist HR/Finance/Ops/PM programs when function_fit <= 0.15)
    specialist_fns = {
        str(f).strip().lower()
        for f in (gates_cfg.get("specialist_target_functions") or SPECIALIST_TARGET_FUNCTIONS)
    }
    max_unrelated_fit = float(gates_cfg.get("unrelated_specialist_max_function_fit", 0.15))
    if student_fn != "unknown" and cand_fn in specialist_fns:
        fn_mult, _ = score_function_fit(student_profile, candidate_row, cfgs)
        if fn_mult <= max_unrelated_fit:
            gate_failures.append(
                {
                    "gate": "unrelated_specialist_mismatch",
                    "reason": (
                        f"Unrelated specialist track blocked: {cand_code} targets specialist function "
                        f"'{cand_fn}' (function_fit={fn_mult:.2f} <= {max_unrelated_fit:.2f}) for "
                        f"student function '{student_fn}'."
                    ),
                }
            )

    return len(gate_failures) == 0, gate_failures, dq_warnings


def filter_candidate_programs(
    programs_df: pd.DataFrame,
    current_program_code: Optional[str] = None,
    preferred_domain: Optional[str] = None,
    student_profile: Optional[Dict[str, Any]] = None,
    configs: Optional[Dict[str, Dict[str, Any]]] = None,
) -> pd.DataFrame:
    """Filter candidate programmes by optional UI domain and eligibility gates.

    When `student_profile` is provided, applies all 5 hard eligibility gates.
    When omitted (legacy callers), excludes `current_program_code` and applies optional domain filter.
    """
    if programs_df.empty:
        return programs_df.copy()

    df = programs_df.copy()
    if preferred_domain and preferred_domain.strip() and preferred_domain.strip() != "All Domains":
        target_dom_lower = preferred_domain.strip().lower()

        def _matches_domain(row: pd.Series) -> bool:
            raw_dom = str(row.get("domain", "")).strip()
            if raw_dom.lower() == target_dom_lower:
                return True
            dom_items = [d.strip().lower() for d in parse_multi_value_field(raw_dom)]
            return target_dom_lower in dom_items

        df = df[df.apply(_matches_domain, axis=1)]

    if student_profile is not None:
        keep_mask = []
        for _, row in df.iterrows():
            ok, _, _ = evaluate_program_eligibility(student_profile, row, configs=configs)
            keep_mask.append(ok)
        df = df[keep_mask]
    else:
        clean_current = standardize_program_code(current_program_code)
        if clean_current and "program_code" in df.columns:
            df = df[df["program_code"].apply(standardize_program_code) != clean_current]

    return df.reset_index(drop=True)


# ==============================================================================
# WEIGHTS & 5-FACTOR SCORING (100 POINTS, CONFIG-DRIVEN)
# ==============================================================================


def normalize_weights(
    custom_weights: Optional[Dict[str, float]] = None,
    has_goal_text: bool = True,
    configs: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, float]:
    """Load scoring weights from config/weights.yaml and return active point weights summing to 100.

    When `has_goal_text` is False, `goal_and_industry` points are redistributed proportionally
    across the remaining 4 factors so total active points still equal 100.0.
    """
    cfgs = configs or load_all_configs()
    cfg_weights = cfgs["weights"].get("scoring", {}).get("weights", {})
    factor_keys = (
        "function_fit",
        "complement_and_novelty",
        "seniority_and_experience",
        "level_step",
        "goal_and_industry",
    )
    merged: Dict[str, float] = {}
    for key in factor_keys:
        if custom_weights and key in custom_weights:
            merged[key] = float(custom_weights[key])
        else:
            merged[key] = float(cfg_weights.get(key, 0.0))

    if not has_goal_text:
        merged["goal_and_industry"] = 0.0

    total = sum(merged.values())
    if total <= 0:
        return {
            "function_fit": 30.0,
            "complement_and_novelty": 25.0,
            "seniority_and_experience": 20.0,
            "level_step": 15.0,
            "goal_and_industry": 10.0,
        }
    return {k: (v / total) * 100.0 for k, v in merged.items()}


def score_function_fit(
    student_profile: Dict[str, Any],
    candidate_row: pd.Series,
    configs: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Tuple[float, Dict[str, Any]]:
    """Factor 1 (30 pts): Function fit multiplier from config/function_fit.yaml."""
    cfgs = configs or load_all_configs()
    fn_cfg = cfgs["function_fit"]
    matrix = fn_cfg.get("matrix", {})

    student_fn = student_profile.get("function", "unknown")
    target_fn = (_clean_opt_str(candidate_row.get("target_function")) or "general_mgmt").lower()
    target_track = (_clean_opt_str(candidate_row.get("career_track")) or "").lower()
    cand_level = int(float(candidate_row["level_rank"])) if pd.notna(candidate_row.get("level_rank")) else 0

    if student_fn == "unknown":
        mult = float(fn_cfg.get("unknown_student_function", 0.5))
    elif (
        target_fn in {"technology", "ai"}
        and target_track == "leadership"
        and cand_level >= 4
        and student_fn != "technology"
    ):
        overrides = fn_cfg.get("technology_leadership_non_tech_overrides", {})
        mult = float(overrides.get(student_fn, fn_cfg.get("default_mismatch", 0.1)))
    else:
        row_map = matrix.get(student_fn, {})
        mult = float(row_map.get(target_fn, fn_cfg.get("default_mismatch", 0.1)))

    return mult, {
        "student_function": student_fn,
        "target_function": target_fn,
        "multiplier": round(mult, 4),
    }


def score_complement_and_novelty(
    student_profile: Dict[str, Any],
    candidate_row: pd.Series,
    configs: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Tuple[float, Dict[str, Any]]:
    """Factor 2 (25 pts): Career track transition table minus skill-token overlap penalty."""
    cfgs = configs or load_all_configs()
    trk_cfg = cfgs["track_transition"]
    transitions = trk_cfg.get("transitions", {})

    target_track = (_clean_opt_str(candidate_row.get("career_track")) or "").lower()
    target_domain = (_clean_opt_str(candidate_row.get("domain")) or "").lower()

    known_tracks: Set[str] = student_profile.get("known_tracks", set())
    known_domains: Set[str] = student_profile.get("known_domains", set())
    known_skill_tokens: Set[str] = student_profile.get("known_skill_tokens", set())

    # Determine primary current track for lookup and template output
    curr_prog = student_profile.get("current_program")
    primary_curr_track: Optional[str] = None
    if curr_prog is not None:
        primary_curr_track = (_clean_opt_str(curr_prog.get("career_track")) or "").lower() or None
    if primary_curr_track is None and known_tracks:
        primary_curr_track = sorted(known_tracks)[0]

    same_track_and_domain = bool(
        target_track and target_domain and (target_track in known_tracks) and (target_domain in known_domains)
    )

    if same_track_and_domain:
        base_transition = float(trk_cfg.get("same_track_and_same_domain_score", 0.0))
    elif primary_curr_track and primary_curr_track in transitions:
        base_transition = float(
            transitions[primary_curr_track].get(
                target_track, trk_cfg.get("unknown_current_track_score", 0.55)
            )
        )
    else:
        base_transition = float(trk_cfg.get("unknown_current_track_score", 0.55))

    # Skill novelty & overlap penalty
    cand_skills = parse_normalized_skills(candidate_row.get("skills_covered"))
    cand_skill_tokens = normalize_skill_tokens(cand_skills)

    new_skills_count = 0
    total_skills_count = len(cand_skills)
    for skill_item in cand_skills:
        s_tokens = tokenize_for_overlap(skill_item)
        if not s_tokens:
            new_skills_count += 1
            continue
        if known_skill_tokens:
            overlap = len(s_tokens & known_skill_tokens) / len(s_tokens)
            if overlap < 0.5:
                new_skills_count += 1
        else:
            new_skills_count += 1

    if cand_skill_tokens and known_skill_tokens:
        token_overlap_ratio = len(cand_skill_tokens & known_skill_tokens) / len(cand_skill_tokens)
    elif not cand_skill_tokens and known_skill_tokens:
        # Neutral fallback so programs with blank skills_covered do not get a free 0-penalty novelty bonus
        token_overlap_ratio = float(trk_cfg.get("missing_skills_default_overlap", 0.25))
    else:
        token_overlap_ratio = 0.0

    track_w = float(trk_cfg.get("track_transition_weight", 0.55))
    novelty_w = float(trk_cfg.get("skill_novelty_weight", 0.45))
    skill_novelty = max(0.0, min(1.0, 1.0 - token_overlap_ratio))
    overlap_penalty = float(trk_cfg.get("skill_overlap_penalty_max", 0.35)) * token_overlap_ratio
    final_score = max(0.0, min(1.0, track_w * base_transition + novelty_w * skill_novelty))

    return final_score, {
        "current_track": primary_curr_track or "unknown",
        "target_track": target_track or "unknown",
        "same_track_and_domain": same_track_and_domain,
        "base_transition": round(base_transition, 4),
        "skill_novelty": round(skill_novelty, 4),
        "token_overlap_ratio": round(token_overlap_ratio, 4),
        "overlap_penalty": round(overlap_penalty, 4),
        "new_skills_count": new_skills_count,
        "total_skills_count": total_skills_count,
    }


def score_seniority_and_experience(
    student_profile: Dict[str, Any],
    candidate_row: pd.Series,
    configs: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Tuple[float, Dict[str, Any]]:
    """Factor 3 (20 pts): Seniority & experience band fit.

    Full points inside [min_seniority_level, max_seniority_level] and meeting minimum_experience_years;
    reduced when seniority sits at the very top of a band or experience is far above minimum.
    """
    cfgs = configs or load_all_configs()
    params = cfgs["weights"].get("seniority_and_experience_params", {})

    student_sen = student_profile.get("seniority_level", 2)
    exp_years = student_profile.get("experience_years")

    min_sen = int(float(candidate_row["min_seniority_level"]))
    max_sen = (
        int(float(candidate_row["max_seniority_level"]))
        if pd.notna(candidate_row.get("max_seniority_level"))
        else None
    )
    cand_level = int(float(candidate_row["level_rank"]))
    min_exp = (
        float(candidate_row["minimum_experience_years"])
        if pd.notna(candidate_row.get("minimum_experience_years"))
        else None
    )

    score = 1.0
    top_band_penalty = 0.0
    if max_sen is not None:
        band_span = max_sen - min_sen
        if band_span > 0 and student_sen == max_sen and cand_level < 5:
            if band_span >= int(params.get("wide_band_min_span", 2)):
                top_band_penalty = float(params.get("top_of_wide_band_penalty", 0.15))
            else:
                top_band_penalty = float(params.get("top_of_narrow_band_penalty", 0.08))
    elif cand_level < 5 and (student_sen - min_sen) >= int(params.get("wide_band_min_span", 2)):
        top_band_penalty = float(params.get("top_of_narrow_band_penalty", 0.08))
    score -= top_band_penalty

    over_exp_penalty = 0.0
    if min_exp is None or exp_years is None:
        score *= float(params.get("missing_min_exp_factor", 0.75))
    elif cand_level < 5:
        grace = float(params.get("over_experience_grace_years", 10.0))
        excess = exp_years - min_exp
        if excess > grace:
            per_yr = float(params.get("over_experience_penalty_per_year", 0.025))
            max_pen = float(params.get("over_experience_max_penalty", 0.25))
            over_exp_penalty = min(max_pen, (excess - grace) * per_yr)
            score -= over_exp_penalty

    floor = float(params.get("min_factor_floor", 0.30))
    score = max(floor, min(1.0, score))

    return score, {
        "seniority_level": student_sen,
        "min_seniority_level": min_sen,
        "max_seniority_level": max_sen,
        "experience_years": exp_years,
        "minimum_experience_years": min_exp,
        "top_band_penalty": round(top_band_penalty, 4),
        "over_exp_penalty": round(over_exp_penalty, 4),
    }


def score_level_step(
    student_profile: Dict[str, Any],
    candidate_row: pd.Series,
    configs: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Tuple[float, Dict[str, Any]]:
    """Factor 4 (15 pts): Level step relative to highest_completed_level."""
    cfgs = configs or load_all_configs()
    lvl_cfg = cfgs["weights"].get("level_step_scores", {})

    highest_lvl = student_profile.get("highest_completed_level")
    cand_lvl = int(float(candidate_row["level_rank"]))
    student_fn = student_profile.get("function", "unknown")
    target_fn = (_clean_opt_str(candidate_row.get("target_function")) or "").lower()

    is_diff_fn_complement = (
        student_fn != "unknown"
        and target_fn != student_fn
        and target_fn not in {"general_mgmt", "strategy", "innovation"}
        and not (student_fn == "technology" and target_fn == "ai")
    )

    if highest_lvl is None:
        score = float(lvl_cfg.get("unknown_completed_level", 0.5))
        step = None
        level_gap = 0
    else:
        step = cand_lvl - highest_lvl
        ideal_target_level = min(5, highest_lvl + 1)
        level_gap = abs(cand_lvl - ideal_target_level)
        if step == -1:
            score = float(lvl_cfg.get("step_minus_one", 0.0))
        elif step <= -2:
            score = float(lvl_cfg.get("step_minus_two_or_more", 0.0))
        elif is_diff_fn_complement:
            score = float(lvl_cfg.get("different_function_complement", 0.5))
        elif step == 1:
            score = float(lvl_cfg.get("step_plus_one", 1.0))
        elif step == 2:
            score = float(lvl_cfg.get("step_plus_two", 0.75))
        elif step == 0:
            score = float(lvl_cfg.get("step_equal", 0.5))
        else:
            score = float(lvl_cfg.get("step_large_jump", 0.55))

    return score, {
        "completed_level": highest_lvl,
        "target_level": cand_lvl,
        "level_step": step,
        "level_rank_gap": level_gap,
        "is_different_function_complement": is_diff_fn_complement,
    }


def _score_industry_match(
    current_industry: Optional[str],
    target_industries_raw: Any,
    params: Dict[str, Any],
) -> Tuple[float, str]:
    """Compute minor industry match signal (exact / neutral / mismatch).

    Handles both explicit industry lists and 'Cross-industry (Industry A; Industry B; ...)'
    strings consistently: matching an explicitly listed industry scores matched (1.0),
    unmatched cross-industry/agnostic/unspecified scores neutral (0.5), and unmatched
    narrow specialist lists (e.g. Finance-only) score mismatch (0.2).
    """
    raw_target = (_clean_opt_str(target_industries_raw) or "").lower()
    if not current_industry or not raw_target or raw_target == "all":
        return float(params.get("industry_neutral", 0.5)), "neutral"

    is_broad = (
        "not specified" in raw_target
        or "cross-industry" in raw_target
        or "industry-agnostic" in raw_target
    )

    # Extract explicit industry list tokens (ignoring generic boilerplate words)
    stripped_boilerplate = re.sub(
        r"not specified|cross-industry|industry-agnostic|examples cover|includes functions such as",
        " ",
        raw_target,
    )
    target_tokens = tokenize_for_overlap(stripped_boilerplate)

    ind_key = current_industry.strip().lower()
    student_tokens = INDUSTRY_SYNONYMS.get(ind_key, tokenize_for_overlap(current_industry))

    if target_tokens and (student_tokens & target_tokens):
        return float(params.get("industry_exact_match", 1.0)), "matched"
    if is_broad or not target_tokens:
        return float(params.get("industry_neutral", 0.5)), "neutral"
    return float(params.get("industry_mismatch", 0.2)), "mismatch"


def score_goal_and_industry(
    student_profile: Dict[str, Any],
    candidate_row: pd.Series,
    configs: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Tuple[Optional[float], Dict[str, Any]]:
    """Factor 5 (10 pts): Match goal_text tokens to skills_covered, domain, and target_roles,
    plus current_industry vs target_industries as a minor tiebreak.

    Returns (None, meta) when goal_text is empty so its weight is redistributed proportionally.
    """
    cfgs = configs or load_all_configs()
    params = cfgs["weights"].get("goal_and_industry_params", {})

    ind_score, ind_status = _score_industry_match(
        student_profile.get("current_industry"),
        candidate_row.get("target_industries"),
        params,
    )

    goal_text = student_profile.get("goal_text")
    goal_tokens = tokenize_for_overlap(goal_text)
    if not goal_tokens:
        if ind_status in {"matched", "mismatch"}:
            return ind_score, {
                "goal_active": False,
                "industry_active": True,
                "matched_goal_tokens": [],
                "industry_status": ind_status,
                "industry_score": round(ind_score, 4),
            }
        return None, {
            "goal_active": False,
            "industry_active": False,
            "matched_goal_tokens": [],
            "industry_status": ind_status,
            "industry_score": round(ind_score, 4),
        }

    cand_skills_clean = " ".join(parse_normalized_skills(candidate_row.get("skills_covered")))
    cand_goal_text = " ".join(
        [
            cand_skills_clean,
            _clean_opt_str(candidate_row.get("domain")) or "",
            _clean_opt_str(candidate_row.get("target_roles")) or "",
        ]
    )
    cand_tokens = tokenize_for_overlap(cand_goal_text)
    matched = sorted(goal_tokens & cand_tokens)
    goal_recall = len(matched) / max(1, min(len(goal_tokens), 6))
    goal_recall = min(1.0, goal_recall)

    goal_subw = float(params.get("goal_subweight", 0.85))
    ind_subw = float(params.get("industry_subweight", 0.15))
    combined = max(0.0, min(1.0, goal_subw * goal_recall + ind_subw * ind_score))

    return combined, {
        "goal_active": True,
        "industry_active": True,
        "matched_goal_tokens": matched,
        "goal_recall": round(goal_recall, 4),
        "industry_status": ind_status,
        "industry_score": round(ind_score, 4),
    }


# ==============================================================================
# TEMPLATE-ONLY REASONS (NO FREE-TEXT CLAIMS)
# ==============================================================================


def build_template_reasons(
    fn_meta: Dict[str, Any],
    comp_meta: Dict[str, Any],
    sen_meta: Dict[str, Any],
    lvl_meta: Dict[str, Any],
    goal_meta: Dict[str, Any],
) -> List[str]:
    """Generate deterministic reasons strictly from templates filled with matched fields."""
    reasons: List[str] = []

    # 1. Function fit template
    s_fn = fn_meta["student_function"]
    t_fn = fn_meta["target_function"]
    if s_fn == "unknown":
        reasons.append(
            f"Student function is unknown; neutral function fit applied for {t_fn}."
        )
    elif s_fn == t_fn:
        reasons.append(
            f"Matches student function ({s_fn}) with program target function ({t_fn})."
        )
    elif t_fn in {"general_mgmt", "strategy", "innovation"}:
        reasons.append(
            f"Broadens student function ({s_fn}) into {t_fn.replace('_', ' ')}."
        )
    elif t_fn in {"technology", "ai"}:
        reasons.append(
            f"Complements student function ({s_fn}) with {t_fn} capabilities."
        )
    else:
        reasons.append(
            f"Cross-function transition from {s_fn} to {t_fn}."
        )

    # 2. Career track transition template
    curr_track = comp_meta["current_track"]
    target_track = comp_meta["target_track"]
    if curr_track != "unknown":
        reasons.append(f"Moves from {curr_track} to {target_track}.")
    else:
        reasons.append(f"Targets the {target_track} track (current program track unavailable).")

    # 3. Seniority & experience template
    if sen_meta.get("max_seniority_level") is not None:
        reasons.append(
            f"Student seniority is {sen_meta['seniority_level']}; "
            f"program needs {sen_meta['min_seniority_level']} to {sen_meta['max_seniority_level']}."
        )
    else:
        reasons.append(
            f"Student seniority is {sen_meta['seniority_level']}; "
            f"program requires seniority {sen_meta['min_seniority_level']}+."
        )
    if sen_meta.get("experience_years") is not None and sen_meta.get("minimum_experience_years") is not None:
        reasons.append(
            f"Student has {sen_meta['experience_years']:g} years experience; "
            f"program requires {sen_meta['minimum_experience_years']:g}+ years."
        )

    # 4. Skills novelty template
    total_skills = comp_meta["total_skills_count"]
    new_skills = comp_meta["new_skills_count"]
    if total_skills > 0:
        reasons.append(f"{new_skills} of {total_skills} skills are new.")
    else:
        reasons.append("Program skills list is not specified in catalogue.")

    # 5. Level step template
    if lvl_meta.get("completed_level") is not None:
        reasons.append(
            f"Program level is {lvl_meta['target_level']} vs completed level {lvl_meta['completed_level']}."
        )

    # 6. Goal template (only when goal_text is present and matches tokens)
    matched_goal = goal_meta.get("matched_goal_tokens", [])
    if goal_meta.get("goal_active") and matched_goal:
        preview = ", ".join(matched_goal[:5])
        reasons.append(f"Goal matches {len(matched_goal)} keyword(s): {preview}.")

    return reasons


# ==============================================================================
# CANDIDATE SCORING, RE-RANKING & TOP-LEVEL ORCHESTRATION
# ==============================================================================


def score_candidate_program(
    student_profile: Dict[str, Any],
    candidate_row: pd.Series,
    weights: Optional[Dict[str, float]] = None,
    configs: Optional[Dict[str, Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Score a single eligible candidate program across the 5 config-driven factors."""
    cfgs = configs or load_all_configs()

    fn_val, fn_meta = score_function_fit(student_profile, candidate_row, cfgs)
    comp_val, comp_meta = score_complement_and_novelty(student_profile, candidate_row, cfgs)
    sen_val, sen_meta = score_seniority_and_experience(student_profile, candidate_row, cfgs)
    lvl_val, lvl_meta = score_level_step(student_profile, candidate_row, cfgs)
    goal_val, goal_meta = score_goal_and_industry(student_profile, candidate_row, cfgs)

    factor5_active = goal_val is not None
    has_goal = bool(goal_meta.get("goal_active", False))
    active_weights = normalize_weights(weights, has_goal_text=factor5_active, configs=cfgs)

    fn_pts = fn_val * active_weights["function_fit"]
    comp_pts = comp_val * active_weights["complement_and_novelty"]
    sen_pts = sen_val * active_weights["seniority_and_experience"]
    lvl_pts = lvl_val * active_weights["level_step"]
    goal_pts = (goal_val or 0.0) * active_weights["goal_and_industry"] if factor5_active else 0.0

    total_score = round(min(100.0, max(0.0, fn_pts + comp_pts + sen_pts + lvl_pts + goal_pts)), 1)

    factor_breakdown = {
        "function_fit": {
            "score_0_to_1": round(fn_val, 4),
            "score_0_to_100": round(fn_val * 100.0, 1),
            "active_weight": round(active_weights["function_fit"], 2),
            "points": round(fn_pts, 2),
        },
        "complement_and_novelty": {
            "score_0_to_1": round(comp_val, 4),
            "score_0_to_100": round(comp_val * 100.0, 1),
            "active_weight": round(active_weights["complement_and_novelty"], 2),
            "points": round(comp_pts, 2),
        },
        "seniority_and_experience": {
            "score_0_to_1": round(sen_val, 4),
            "score_0_to_100": round(sen_val * 100.0, 1),
            "active_weight": round(active_weights["seniority_and_experience"], 2),
            "points": round(sen_pts, 2),
        },
        "level_step": {
            "score_0_to_1": round(lvl_val, 4),
            "score_0_to_100": round(lvl_val * 100.0, 1),
            "active_weight": round(active_weights["level_step"], 2),
            "points": round(lvl_pts, 2),
        },
        "goal_and_industry": {
            "score_0_to_1": round(goal_val, 4) if factor5_active else None,
            "score_0_to_100": round(goal_val * 100.0, 1) if factor5_active else None,
            "active_weight": round(active_weights["goal_and_industry"], 2),
            "points": round(goal_pts, 2) if factor5_active else None,
            "goal_active": bool(goal_meta.get("goal_active", False)),
            "industry_active": bool(goal_meta.get("industry_active", False)),
            "industry_status": goal_meta.get("industry_status", "neutral"),
        },
    }

    reasons = build_template_reasons(fn_meta, comp_meta, sen_meta, lvl_meta, goal_meta)

    # Verification notes (factual catalogue fields only)
    potential_gaps: List[str] = []
    qual_req = _clean_opt_str(candidate_row.get("qualification_level_min")) or "Not Specified"
    if "50%" in qual_req or "45%" in qual_req:
        potential_gaps.append(f"Verify graduation score requirement: {qual_req}.")
    if "sop" in qual_req.lower():
        potential_gaps.append("Verify Statement of Purpose (SOP) screening requirement.")
    if "attendance" in qual_req.lower():
        potential_gaps.append("Confirm attendance requirement for completion certificate.")
    if sen_meta["minimum_experience_years"] is None:
        potential_gaps.append("Program minimum_experience_years is blank in catalogue; verify manually.")
    if comp_meta["total_skills_count"] == 0:
        potential_gaps.append("Program skills_covered is blank in catalogue.")
    if str(student_profile.get("working_status") or "").strip().lower() == "no":
        potential_gaps.append("Student working_status is 'no'; verify current employment eligibility.")

    prog_code = standardize_program_code(candidate_row.get("program_code")) or ""
    prog_name = _clean_opt_str(candidate_row.get("program_name")) or prog_code
    family_id = _clean_opt_str(candidate_row.get("program_family_id")) or prog_code
    institute = _normalize_institute_name(candidate_row.get("institute"))
    domain = _clean_opt_str(candidate_row.get("domain")) or "Not Specified"
    career_track = (_clean_opt_str(candidate_row.get("career_track")) or "unknown").lower()
    target_function = (_clean_opt_str(candidate_row.get("target_function")) or "unknown").lower()
    level_rank = int(float(candidate_row["level_rank"]))
    min_sen = int(float(candidate_row["min_seniority_level"]))
    max_sen = (
        int(float(candidate_row["max_seniority_level"]))
        if pd.notna(candidate_row.get("max_seniority_level"))
        else None
    )
    duration = _clean_opt_str(candidate_row.get("duration")) or "Not Specified"

    active_signals_count = int(student_profile.get("active_signals_count", 5 if has_goal else 4))
    signals_summary = f"based on {active_signals_count} signals"

    student_attrs_used = {
        "function": student_profile.get("function"),
        "seniority_level": student_profile.get("seniority_level"),
        "seniority_confidence": student_profile.get("seniority_confidence"),
        "experience_years": student_profile.get("experience_years"),
        "qualification_ordinal": student_profile.get("qualification_ordinal"),
        "highest_completed_level": student_profile.get("highest_completed_level"),
        "known_tracks": sorted(student_profile.get("known_tracks", set())),
        "known_domains": sorted(student_profile.get("known_domains", set())),
        "current_industry": student_profile.get("current_industry"),
        "has_goal_text": has_goal,
    }

    return {
        "program_code": prog_code,
        "program_name": prog_name,
        "program_family_id": family_id,
        "program_family_label": format_family_label(family_id),
        "program_family_display": f"{format_family_label(family_id)}: {institute}",
        "institute": institute,
        "institute_alternatives": [],
        "domain": domain,
        "career_track": career_track,
        "target_function": target_function,
        "level_rank": level_rank,
        "level_rank_gap": lvl_meta["level_rank_gap"],
        "industry_score": goal_meta["industry_score"],
        "industry_status": goal_meta["industry_status"],
        "min_seniority_level": min_sen,
        "max_seniority_level": max_sen,
        "minimum_experience_years": sen_meta["minimum_experience_years"],
        "qualification_level_min": qual_req,
        "qualification_requirements": qual_req,
        "prerequisites": qual_req,
        "program_level": f"Level {level_rank} ({career_track.replace('_', ' ').title()})",
        "duration": duration,
        # Primary score & breakdown
        "score": total_score,
        "overall_match_score": total_score,
        "factor_breakdown": factor_breakdown,
        "reasons": reasons,
        "match_reasons": reasons,
        "potential_gaps": potential_gaps,
        "student_attributes_used": student_attrs_used,
        # Convenience factor score keys (0-100 scale)
        "function_fit_score": round(fn_val * 100.0, 1),
        "complement_and_novelty_score": round(comp_val * 100.0, 1),
        "seniority_and_experience_score": round(sen_val * 100.0, 1),
        "level_step_score": round(lvl_val * 100.0, 1),
        "goal_and_industry_score": round(goal_val * 100.0, 1) if factor5_active else None,
        "has_goal_text": has_goal,
        "factor5_active": factor5_active,
        "active_signals_count": active_signals_count,
        "signals_summary": signals_summary,
        "effective_weights": active_weights,
        "data_coverage_ratio": student_profile.get("coverage_ratio", 1.0),
    }


def _tiebreak_key(item: Dict[str, Any]) -> Tuple[float, int, str]:
    """Deterministic tiebreak: higher score, then lower level_rank gap, then program_code alphabetically."""
    return (
        -float(item["score"]),
        int(item.get("level_rank_gap", 0)),
        str(item["program_code"]),
    )


def _deterministic_only_key(item: Dict[str, Any]) -> Tuple[int, str, float]:
    """Deterministic tiebreak applied when candidates are within tie_margin:
    lower level_rank gap, then program_code alphabetically."""
    return (
        int(item.get("level_rank_gap", 0)),
        str(item["program_code"]),
        -float(item["score"]),
    )


def sort_with_near_ties(
    items: List[Dict[str, Any]],
    tie_margin: float = 2.0,
    scope: str = "family_ranking",
) -> Tuple[List[Dict[str, Any]], List[Dict[str, Any]]]:
    """Sort candidates by score descending, treating candidates within `tie_margin` points as tied
    and breaking ties deterministically (lower level_rank_gap, then program_code alphabetically).

    Returns (ordered_items, near_tie_events).
    """
    if len(items) <= 1:
        return list(items), []

    exact_sorted = sorted(items, key=_tiebreak_key)
    if tie_margin <= 0:
        return exact_sorted, []

    ordered: List[Dict[str, Any]] = []
    near_tie_events: List[Dict[str, Any]] = []

    idx = 0
    n = len(exact_sorted)
    while idx < n:
        anchor_score = float(exact_sorted[idx]["score"])
        cluster = [exact_sorted[idx]]
        j = idx + 1
        while j < n and (anchor_score - float(exact_sorted[j]["score"])) < tie_margin:
            cluster.append(exact_sorted[j])
            j += 1

        if len(cluster) > 1:
            cluster_resolved = sorted(cluster, key=_deterministic_only_key)
            for pos in range(len(cluster_resolved) - 1):
                first = cluster_resolved[pos]
                second = cluster_resolved[pos + 1]
                event = {
                    "event": "near_tie",
                    "scope": scope,
                    "tie_margin": float(tie_margin),
                    "first_code": first["program_code"],
                    "first_family": first["program_family_id"],
                    "first_score": float(first["score"]),
                    "second_code": second["program_code"],
                    "second_family": second["program_family_id"],
                    "second_score": float(second["score"]),
                    "score_diff": round(abs(float(first["score"]) - float(second["score"])), 2),
                    "tiebreak_rule": "lower_level_rank_gap_then_program_code_asc",
                }
                near_tie_events.append(event)
                logger.info(
                    "near_tie [%s]: %s (%.1f) vs %s (%.1f), diff=%.2f < margin=%.1f -> deterministic order %s before %s",
                    scope,
                    first["program_code"],
                    first["score"],
                    second["program_code"],
                    second["score"],
                    event["score_diff"],
                    tie_margin,
                    first["program_code"],
                    second["program_code"],
                )
            ordered.extend(cluster_resolved)
        else:
            ordered.extend(cluster)
        idx = j

    return ordered, near_tie_events


def _canonical_family_group_key(item: Dict[str, Any]) -> str:
    """Group key for near-duplicate CXO role families (e.g. FAM_CTO and FAM_IIM_TRICHY_CTO)."""
    fam = str(item["program_family_id"]).strip()
    # Strip known institute prefix inside a family ID (e.g. FAM_IIM_TRICHY_CTO -> FAM_CTO)
    normalized = re.sub(r"^FAM_(?:IIM|IIT|XLRI|SPJAIN)_[A-Z]+_", "FAM_", fam)
    return normalized


def rerank_candidates(
    scored_candidates: List[Dict[str, Any]],
    top_k: int = 3,
    min_score_threshold: float = 40.0,
    max_same_track: int = 2,
    track_caps: Optional[Dict[str, int]] = None,
    tie_margin: float = 2.0,
    near_ties_out: Optional[List[Dict[str, Any]]] = None,
) -> List[Dict[str, Any]]:
    """Apply post-scoring re-ranking rules:
    1. Collapse to one program per program_family_id (and near-duplicate institute-prefixed family,
       keeping highest score / near-tie winner and attaching sibling institutes as alternatives).
    2. Drop anything below min_score_threshold.
    3. Sort with near-tie handling (diff < tie_margin broken by level_rank_gap asc, program_code asc).
    4. Keep at most `max_same_track` (or per-track cap in `track_caps`) programs of the same
       career_track in the top `top_k`.
    """
    if not scored_candidates:
        return []

    all_near_ties: List[Dict[str, Any]] = []

    # 1. Group by canonical program family (collapsing exact program_family_id and institute-prefixed duplicates)
    by_family: Dict[str, List[Dict[str, Any]]] = {}
    for cand in scored_candidates:
        fam_key = _canonical_family_group_key(cand)
        by_family.setdefault(fam_key, []).append(cand)

    family_primaries: List[Dict[str, Any]] = []
    for fam_key, members in by_family.items():
        # Within a family, always pick the highest-scoring eligible institute as primary so a
        # lower-scoring sibling never drags down the family's score in cross-family ranking.
        members_sorted = sorted(members, key=_tiebreak_key)
        primary = dict(members_sorted[0])
        alternatives = [
            {
                "program_code": m["program_code"],
                "program_name": m["program_name"],
                "institute": m["institute"],
                "score": m["score"],
            }
            for m in members_sorted[1:]
        ]
        all_institutes: List[str] = []
        for m in members_sorted:
            if m["institute"] not in all_institutes:
                all_institutes.append(m["institute"])
        primary["institute_alternatives"] = alternatives
        primary["all_family_institutes"] = all_institutes
        primary["program_family_label"] = format_family_label(fam_key)
        primary["program_family_display"] = (
            f"{primary['program_family_label']}: {' / '.join(all_institutes)}"
        )
        family_primaries.append(primary)

    # 2. Drop below min_score_threshold
    above_threshold = [
        p for p in family_primaries if float(p["score"]) >= float(min_score_threshold)
    ]

    # 3. Deterministic sort across families with near-tie margin
    ranked_families, ranking_ties = sort_with_near_ties(
        above_threshold, tie_margin=tie_margin, scope="family_ranking"
    )
    all_near_ties.extend(ranking_ties)
    if near_ties_out is not None:
        near_ties_out.extend(all_near_ties)

    # 4. Career track diversity cap (at most track_caps[trk] or max_same_track in top_k)
    caps = track_caps or {}
    selected: List[Dict[str, Any]] = []
    track_counts: Dict[str, int] = {}
    for cand in ranked_families:
        if len(selected) >= max(1, int(top_k)):
            break
        trk = cand["career_track"]
        trk_limit = min(max_same_track, int(caps.get(trk, max_same_track)))
        if track_counts.get(trk, 0) >= trk_limit:
            continue
        track_counts[trk] = track_counts.get(trk, 0) + 1
        rec = dict(cand)
        rec["rank"] = len(selected) + 1
        selected.append(rec)

    return selected


def rank_candidate_programs(
    student_record: Any,
    programs_df: pd.DataFrame,
    top_k: Optional[int] = None,
    preferred_domain: Optional[str] = None,
    weights: Optional[Dict[str, float]] = None,
    min_score_threshold: Optional[float] = None,
    max_same_track: Optional[int] = None,
    configs: Optional[Dict[str, Dict[str, Any]]] = None,
    enable_logging: bool = True,
    log_path: Optional[Path] = None,
) -> Dict[str, Any]:
    """Run full ProgramMatch AI pipeline: derive fields -> eligibility gates -> score -> re-rank -> log."""
    cfgs = configs or load_all_configs()
    scoring_cfg = cfgs["weights"].get("scoring", {})
    eff_top_k = int(top_k if top_k is not None else scoring_cfg.get("top_k", 3))
    eff_min_score = float(
        min_score_threshold
        if min_score_threshold is not None
        else scoring_cfg.get("min_score_threshold", 40.0)
    )
    eff_max_track = int(
        max_same_track
        if max_same_track is not None
        else scoring_cfg.get("max_same_track_in_top_3", 2)
    )
    eff_tie_margin = float(scoring_cfg.get("tie_margin", 2.0))

    student_profile = extract_student_profile(student_record, programs_df, configs=cfgs)

    warnings_list: List[str] = []
    data_quality_warnings: List[str] = []

    if student_profile.get("current_program") is None:
        curr_code = student_profile.get("current_program_code") or "MISSING"
        warnings_list.append(
            f"Current programme '{curr_code}' was not found in Programs.csv. "
            "No assumptions are made about its curriculum."
        )

    # Apply optional UI domain filter first (without masking gate removals on domain-filtered subset)
    domain_filtered_df = programs_df.copy()
    if preferred_domain and preferred_domain.strip() and preferred_domain.strip() != "All Domains":
        target_dom_lower = preferred_domain.strip().lower()

        def _matches_domain(row: pd.Series) -> bool:
            raw_dom = str(row.get("domain", "")).strip()
            if raw_dom.lower() == target_dom_lower:
                return True
            dom_items = [d.strip().lower() for d in parse_multi_value_field(raw_dom)]
            return target_dom_lower in dom_items

        domain_filtered_df = domain_filtered_df[domain_filtered_df.apply(_matches_domain, axis=1)].reset_index(drop=True)

    # Run hard eligibility gates on every program
    eligible_rows: List[pd.Series] = []
    gate_removals: Dict[str, List[Dict[str, Any]]] = {}

    for _, row in domain_filtered_df.iterrows():
        prog_code = standardize_program_code(row.get("program_code")) or "UNKNOWN"
        is_ok, failures, dq_warns = evaluate_program_eligibility(
            student_profile, row, configs=cfgs
        )
        for w in dq_warns:
            if w not in data_quality_warnings:
                data_quality_warnings.append(w)
        if is_ok:
            eligible_rows.append(row)
        else:
            gate_removals[prog_code] = failures

    # Score all eligible candidates
    scored_eligible: List[Dict[str, Any]] = []
    for row in eligible_rows:
        scored = score_candidate_program(
            student_profile=student_profile,
            candidate_row=row,
            weights=weights,
            configs=cfgs,
        )
        scored_eligible.append(scored)

    # Re-rank: family collapse, threshold drop, near-tie deterministic tiebreak, career track cap
    near_ties: List[Dict[str, Any]] = []
    top_results = rerank_candidates(
        scored_candidates=scored_eligible,
        top_k=eff_top_k,
        min_score_threshold=eff_min_score,
        max_same_track=eff_max_track,
        track_caps=scoring_cfg.get("track_caps"),
        tie_margin=eff_tie_margin,
        near_ties_out=near_ties,
    )

    has_goal = bool(student_profile.get("has_goal_text"))
    active_signals_count = int(student_profile.get("active_signals_count", 5 if has_goal else 4))
    signals_summary = str(student_profile.get("signals_summary", f"based on {active_signals_count} signals"))
    no_strong_match = len(top_results) == 0

    if no_strong_match:
        warnings_list.append(
            "No strong match: no eligible programmes met the eligibility gates and minimum score threshold."
        )

    config_versions = get_config_versions()

    # Structured PII-free logging
    log_entry = build_recommendation_log_entry(
        student_id=student_profile["student_id"],
        config_versions=config_versions,
        derived_fields=student_profile["derived_fields"],
        eligible_programs=scored_eligible,
        top_recommendations=top_results,
        gate_removals=gate_removals,
        data_quality_warnings=data_quality_warnings,
        near_ties=near_ties,
    )
    if enable_logging:
        try:
            log_recommendation_event(log_entry, log_path=log_path)
        except Exception as exc:
            logger.warning("Failed to write recommendation log: %s", exc)

    return {
        "student_id": student_profile["student_id"],
        "current_program_code": student_profile["current_program_code"],
        "selected_domain": preferred_domain or "All Domains",
        "config_versions": config_versions,
        "derived_fields": student_profile["derived_fields"],
        "data_coverage_ratio": student_profile["coverage_ratio"],
        "has_goal_text": has_goal,
        "active_signals_count": active_signals_count,
        "signals_summary": signals_summary,
        "weights_used": normalize_weights(weights, has_goal_text=has_goal, configs=cfgs),
        "min_score_threshold": eff_min_score,
        "tie_margin": eff_tie_margin,
        "near_ties": near_ties,
        "no_strong_match": no_strong_match,
        "status": "no_strong_match" if no_strong_match else "ok",
        "eligible_count": len(scored_eligible),
        "eligible_programs": scored_eligible,
        "gate_removals": gate_removals,
        "data_quality_warnings": data_quality_warnings,
        "warnings": warnings_list,
        "recommendations": top_results,
        "audit_log_entry": log_entry,
    }


class CourseRecommender:
    """Core rule-based recommendation engine."""

    def __init__(
        self,
        programs_df: pd.DataFrame,
        config: Optional[Dict[str, Any]] = None,
        enable_logging: bool = True,
        log_path: Optional[Path] = None,
    ):
        self.programs_df = programs_df
        self.config = config or RECOMMENDATION_CONFIG
        self.configs = load_all_configs()
        self.weights = (self.config or {}).get("weights")
        self.enable_logging = enable_logging
        self.log_path = log_path

    def recommend_for_student(
        self,
        student_record: Any,
        top_k: Optional[int] = None,
        preferred_domain: Optional[str] = None,
    ) -> List[Dict[str, Any]]:
        """Return 0 to top_k ranked family recommendations for a student."""
        k = top_k if top_k is not None else int(self.config.get("top_k", 3))
        report = self.evaluate_student_recommendations(
            student_record=student_record,
            top_k=k,
            preferred_domain=preferred_domain,
        )
        return report["recommendations"]

    def evaluate_student_recommendations(
        self,
        student_record: Any,
        top_k: Optional[int] = None,
        preferred_domain: Optional[str] = None,
    ) -> Dict[str, Any]:
        """Return full recommendation payload including derived fields, gates, warnings, and top-K list."""
        k = top_k if top_k is not None else int(self.config.get("top_k", 3))
        min_score = self.config.get("min_score_threshold")
        max_track = self.config.get("max_same_track_in_top_3")
        return rank_candidate_programs(
            student_record=student_record,
            programs_df=self.programs_df,
            top_k=k,
            preferred_domain=preferred_domain,
            weights=self.weights,
            min_score_threshold=min_score,
            max_same_track=max_track,
            configs=self.configs,
            enable_logging=self.enable_logging,
            log_path=self.log_path,
        )
