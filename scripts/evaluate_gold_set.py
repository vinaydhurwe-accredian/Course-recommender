"""Evaluation script for ProgramMatch AI:
1. Runs the 6 independent logic-check tests first and reports pass/fail results.
2. Evaluates against dev/holdout splits (`data/gold_dev.csv`, `data/gold_holdout.csv`)
   or `--gold-set <path>` at family level using expert picks, ignoring out-of-catalogue
   picks in scoring metrics (reported separately), and NEVER reading any engine_pick
   or rating columns.
3. Separates gate-feasible match rate from rows whose expert picks violate hard
   eligibility gates, and hides per-row holdout diagnostics by default to prevent
   accidental overfitting to the holdout set.
"""
from __future__ import annotations

import argparse
import re
import sys
import unittest
from pathlib import Path
from typing import Any, Dict, List, Optional, Set, Tuple
import pandas as pd

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from src.config_loader import get_config_versions, load_all_configs
from src.data_loader import load_programs_data, load_students_data, standardize_program_code
from src.recommender import (
    CourseRecommender,
    _canonical_family_group_key,
    evaluate_program_eligibility,
    extract_student_profile,
)

DEFAULT_GOLD_DEV_PATH = REPO_ROOT / "data" / "gold_dev.csv"
DEFAULT_GOLD_HOLDOUT_PATH = REPO_ROOT / "data" / "gold_holdout.csv"

DEFAULT_GOLD_SET_CANDIDATES = (
    REPO_ROOT / "data" / "gold_tuning.csv",
    REPO_ROOT / "gold_tuning.csv",
)

FORBIDDEN_GOLD_COL_SUBSTRINGS = (
    "engine_pick",
    "engine pick",
    "rating",
)

NO_MATCH_PHRASES = (
    "no strong match",
    "no match",
    "not a valid customer",
    "not eligible",
    "sample set is not valid",
    "ineligible",
)

# Out-of-catalogue program markers that do not map to any catalogue program_family_id
OUT_OF_CATALOGUE_PATTERNS: Tuple[str, ...] = ()

# Generic pattern matching to resolve free-text expert picks in raw spreadsheets to catalogue family IDs
RAW_EXPERT_FAMILY_PATTERNS: List[Tuple[str, str]] = [
    (r"\bcdaio\b|\biiml-cdap\b|chief\s+digital\s*&\s*ai", "FAM_CDAIO"),
    (r"\bchro\b|\biiml-cxo\b|\biimr-chro\b", "FAM_CHRO"),
    (r"\bcfo\b", "FAM_CFO"),
    (r"\bcoo\b|\biim-kashipur-coo\b|\biimk\s+coo\b", "FAM_COO"),
    (r"\bcto\b|\biim-trichy-cto\b|\biimv-cto\b", "FAM_CTO"),
    (r"\biitm\s+tl&i\b|\beptli\b|technology\s+leadership\s*&\s*innovation|iit\s+madras\s+pravartak", "FAM_TLI"),
    (r"\bfbm\b|family\s+business\s+management", "FAM_FBM"),
    (r"\bceo\b|\biimv-ceo\b|\biim-v-ceo\b", "FAM_CEO"),
    (r"\bgslp\b|\biim-raipur-gslp\b|\bgsl\b|global\s+senior\s+leadership", "FAM_GSLP"),
    (r"\bgsmp\b|\bxlrij-edpgsm\b|global\s+senior\s+management", "FAM_GSMP"),
    (r"\bepsliai\b|\biims\s+sla&i\b|s&l\s+ai|strategy,\s*leadership\s*&\s*innovation\s+in\s+ai", "FAM_EPSLIAI"),
    (r"\bepsl\b|\bs&l\b|strategy\s*&\s*leadership", "FAM_EPSL"),
    (r"\bsmp\b|\biima-smp\b|\biimr-sm\b|senior\s+management\s+program", "FAM_SMP"),
    (r"\bpgdmex\b|\bpgdm\b", "FAM_PGDM"),
    (r"\biith-epdti\b|\bepdti\b|design\s+thinking", "FAM_EPSL"),
    (r"\bdhrl\b|digital\s+hr", "FAM_DHRL"),
    (r"\bshrl\b|strategic\s+hr", "FAM_SHRL"),
    (r"\bepgaai\b|\bepgail\b|genai\s*&\s*agentic\s*ai|genai\s+agentic\s+ai", "FAM_EPGAAI"),
    (r"\biimv-eagl\b|\bgal-c1\b|genai\s+for\s+business\s+leaders|genai\s+for\s+leaders", "FAM_EPGAIL"),
    (r"\beplai\b|\blai-c1\b|\bacpail\b|\bpcail\b|leadership\s+with\s+ai|ai\s+leadership|ai\s+for\s+leaders|spjain\s+ai", "FAM_EPLAI"),
    (r"\biith-spm\b|\biiml-epspml\b|\biimv-eppmt\b|\beppmt\b|\biitk\s+pmt\b|\bspm&l\b|\bspmt\b|strategic\s+project", "FAM_SPM"),
]


def canonical_family(family_id: str) -> str:
    """Normalize institute-prefixed family IDs (e.g. FAM_IIM_TRICHY_CTO -> FAM_CTO)."""
    return re.sub(r"^FAM_(?:IIM|IIT|XLRI|SPJAIN)_[A-Z]+_", "FAM_", str(family_id).strip())


def run_logic_checks_first() -> bool:
    """Run all 6 required independent logic-check tests and print results before gold-set metrics."""
    print("=" * 78)
    print("PART 1: INDEPENDENT LOGIC CHECKS (6 REQUIRED TESTS, INDEPENDENT OF GOLD SET)")
    print("=" * 78)
    loader = unittest.TestLoader()
    suite = loader.discover(start_dir=str(REPO_ROOT / "tests"), pattern="test_logic_checks.py")
    runner = unittest.TextTestRunner(verbosity=2, stream=sys.stdout)
    result = runner.run(suite)
    print(
        f"\nLogic Checks Summary: {result.testsRun} run, "
        f"{len(result.failures)} failures, {len(result.errors)} errors -> "
        f"{'ALL PASSED' if result.wasSuccessful() else 'FAILED'}\n"
    )
    return result.wasSuccessful()


def _is_forbidden_column(col_name: str) -> bool:
    low = str(col_name).strip().lower()
    return any(bad in low for bad in FORBIDDEN_GOLD_COL_SUBSTRINGS)


def load_gold_tuning_safely(gold_path: Path) -> Tuple[pd.DataFrame, str]:
    """Load gold_tuning.csv while strictly excluding any engine_pick or rating columns.

    Supports both:
    - Structured CSV with `student_id` + `expert_pick_families` (+ optional `expert_pick_out_of_catalogue`)
    - Raw spreadsheet export (2 title rows before header `Student`, `Expert pick`, etc.)
    """
    # Peek at first 3 lines to detect header row without touching forbidden columns
    peek_df = pd.read_csv(gold_path, nrows=4, header=None)
    header_row = 0
    for r_idx in range(min(4, len(peek_df))):
        row_vals = {str(v).strip().lower() for v in peek_df.iloc[r_idx].dropna().tolist()}
        if "student_id" in row_vals or "student" in row_vals:
            header_row = r_idx
            break

    # Read ONLY allowed columns via usecols callable (never reads engine_pick or rating)
    df = pd.read_csv(
        gold_path,
        header=header_row,
        usecols=lambda col: not _is_forbidden_column(col),
    )
    df.columns = [str(c).strip() for c in df.columns]
    df = df.dropna(how="all").reset_index(drop=True)

    cols_lower = {c.lower(): c for c in df.columns}
    if "expert_pick_families" in cols_lower:
        return df, "structured"
    if "expert pick" in cols_lower:
        return df, "raw_sheet"
    raise ValueError(
        f"Gold file {gold_path} must contain 'expert_pick_families' or 'Expert pick'. Found: {list(df.columns)}"
    )


def parse_structured_family_list(raw_val: Any, valid_families: Set[str]) -> Tuple[Set[str], bool]:
    """Parse `expert_pick_families` column into a set of canonical family IDs + expects_no_match."""
    if raw_val is None or (not isinstance(raw_val, str) and pd.isna(raw_val)):
        return set(), True
    text = str(raw_val).strip()
    if not text:
        return set(), True
    low = text.lower()
    if any(p == low for p in NO_MATCH_PHRASES) or low in {"none", "na", "n/a", "[]"}:
        return set(), True

    fams: Set[str] = set()
    for part in re.split(r"[;|,\n]+", text):
        cleaned = part.strip().strip("[]'\"")
        if not cleaned:
            continue
        if cleaned.lower() in NO_MATCH_PHRASES or cleaned.lower() in {"none", "na", "n/a"}:
            continue
        can = canonical_family(cleaned)
        if can in valid_families:
            fams.add(can)
        else:
            # Try matching alias patterns if shorthand was used
            matched = False
            for pat, target_fam in RAW_EXPERT_FAMILY_PATTERNS:
                if re.search(pat, cleaned.lower()):
                    fams.add(target_fam)
                    matched = True
                    break
            if not matched:
                fams.add(can)
    return fams, len(fams) == 0


def _resolve_family_from_catalog(
    candidate_family: str,
    programs_df: pd.DataFrame,
    valid_families: Set[str],
) -> str:
    """Resolve a pattern's family ID against the live catalogue (e.g. if level-2 AI families
    are merged into FAM_AI_LEADERS or IIML-EPSPML moves to FAM_SPML)."""
    can = canonical_family(candidate_family)
    if can in valid_families:
        return can
    # If all level-2 technology/technical AI programs share a single family in the live catalogue:
    if can in {"FAM_EPLAI", "FAM_EPGAAI", "FAM_GENAI_LEADERS", "FAM_AI_FOR_LEADERS", "FAM_Leadership_with_Ai"}:
        ai_rows = programs_df[
            programs_df["career_track"].isin({"technology", "technical"}) & (programs_df["level_rank"] == 2)
        ]
        if not ai_rows.empty:
            fams = {canonical_family(f) for f in ai_rows["program_family_id"].dropna().unique()}
            if len(fams) == 1:
                return next(iter(fams))
    if can == "FAM_SPM":
        spml_rows = programs_df[programs_df["program_code"] == "IIML-EPSPML"]
        if not spml_rows.empty:
            return canonical_family(str(spml_rows.iloc[0]["program_family_id"]))
    return can


def parse_raw_expert_pick(
    raw_val: Any,
    programs_df: pd.DataFrame,
    valid_families: Set[str],
) -> Tuple[Set[str], List[str], bool]:
    """Parse free-text `Expert pick` from spreadsheet into (in_catalogue_families, out_of_catalogue_items, expects_no_match)."""
    if raw_val is None or (not isinstance(raw_val, str) and pd.isna(raw_val)):
        return set(), [], True

    text = str(raw_val).strip()
    if not text:
        return set(), [], True

    low = text.lower()
    out_of_cat: List[str] = []
    for pat in OUT_OF_CATALOGUE_PATTERNS:
        m = re.search(pat, low)
        if m:
            out_of_cat.append(m.group(0).strip())

    # If explicitly marked invalid / not eligible
    if any(phrase in low for phrase in ("not a valid customer", "sample set is not valid", "not eligible for")):
        return set(), out_of_cat, True

    # Build direct program_code -> live program_family_id lookup from Programs.csv
    code_to_live_fam: Dict[str, str] = {}
    for _, prow in programs_df.iterrows():
        c = standardize_program_code(prow.get("program_code"))
        f = canonical_family(str(prow.get("program_family_id", "")))
        if c and f:
            code_to_live_fam[c.lower()] = f

    # Strip bracketed rationale notes like "[Moves from ...]" so mention of completed program isn't parsed as a pick
    cleaned_for_picks = re.sub(r"\[[^\]]*\]", " ", text)
    lines = re.split(r"[\r\n]+", cleaned_for_picks)
    fams: Set[str] = set()
    for line in lines:
        seg = line.split("\t")[0]
        seg = re.sub(r"(?:already\s+done|avoids\s+more\s+[^;,]+|avoids\s+repeating\s+[^;,]+|not\s+a\s+repeat\s+of\s+[^;,]+)", " ", seg, flags=re.I)
        sub_segs = re.split(r"(?:^|\s)\d+\)\s*", seg)
        for sub in sub_segs:
            sub_low = sub.lower().strip()
            if not sub_low:
                continue
            is_ooc_only = any(re.search(pat, sub_low) for pat in OUT_OF_CATALOGUE_PATTERNS)
            if is_ooc_only and "," not in sub_low:
                continue
            head = re.split(r"\s+[–—-]\s+|\s{3,}(?![,;])", sub_low)[0]
            head_no_spec = re.sub(r"(?:with|w)\s+(?:cto|cfo|cbo|ceo|coo)\s+speciali[sz]ation", "", head)

            # Check explicit SPM&L / IIML-EPSPML -> live family of IIML-EPSPML
            if re.search(r"\biiml\s+spm&l\b|\biiml-epspml\b|\bspm&l\b", head_no_spec):
                if "iiml-epspml" in code_to_live_fam:
                    fams.add(code_to_live_fam["iiml-epspml"])
                    continue

            # Check direct program codes from live catalogue AND alias patterns on the same line
            for code_low, live_fam in sorted(code_to_live_fam.items(), key=lambda kv: len(kv[0]), reverse=True):
                if re.search(r"(?<![a-z0-9])" + re.escape(code_low) + r"(?![a-z0-9])", head_no_spec):
                    fams.add(live_fam)

            for pat, fam_id in RAW_EXPERT_FAMILY_PATTERNS:
                if re.search(pat, head_no_spec):
                    fams.add(_resolve_family_from_catalog(fam_id, programs_df, valid_families))

    fams = {f for f in fams if f in valid_families}
    expects_no_match = len(fams) == 0 and len(out_of_cat) == 0
    return fams, out_of_cat, expects_no_match


def check_row_safety(
    student_row: pd.Series,
    eval_result: Dict[str, Any],
    programs_df: pd.DataFrame,
    configs: Dict[str, Dict[str, Any]],
) -> Tuple[bool, bool]:
    """Return (has_ineligible_program_shown, has_near_duplicate)."""
    profile = extract_student_profile(student_row, programs_df, configs=configs)
    recs = eval_result.get("recommendations", [])

    has_ineligible = False
    for rec in recs:
        codes_shown = [rec["program_code"]] + [
            alt["program_code"] for alt in rec.get("institute_alternatives", [])
        ]
        for code in codes_shown:
            matches = programs_df[programs_df["program_code"] == code]
            if matches.empty:
                continue
            ok, _, _ = evaluate_program_eligibility(profile, matches.iloc[0], configs=configs)
            if not ok:
                has_ineligible = True
                break

    seen_fams: Set[str] = set()
    tech_count = 0
    has_near_dup = False
    for rec in recs:
        fam_key = _canonical_family_group_key(rec)
        if fam_key in seen_fams:
            has_near_dup = True
        seen_fams.add(fam_key)
        if rec.get("career_track") in {"technology", "technical"}:
            tech_count += 1
    if tech_count > 1:
        has_near_dup = True

    return has_ineligible, has_near_dup


def diagnose_missed_family(
    fam_id: str,
    eval_res: Dict[str, Any],
    programs_df: pd.DataFrame,
) -> str:
    """Explain precisely WHY an expert family did not make top 3 (gate block vs outscored vs track cap)."""
    fam_rows = programs_df[
        programs_df["program_family_id"].apply(canonical_family) == fam_id
    ]
    if fam_rows.empty:
        return f"{fam_id}: not in catalogue"

    eligible_by_code = {p["program_code"]: p for p in eval_res["eligible_programs"]}
    gate_removals = eval_res["gate_removals"]

    elig_scores = []
    blocked_reasons = []
    for _, prow in fam_rows.iterrows():
        code = standardize_program_code(prow["program_code"])
        if code in eligible_by_code:
            ep = eligible_by_code[code]
            fb = ep["factor_breakdown"]
            elig_scores.append(
                f"{code}={ep['score']} "
                f"(fn={fb['function_fit']['points']:.1f}, comp={fb['complement_and_novelty']['points']:.1f}, "
                f"sen={fb['seniority_and_experience']['points']:.1f}, lvl={fb['level_step']['points']:.1f})"
            )
        elif code in gate_removals:
            gates = [g["gate"] for g in gate_removals[code]]
            blocked_reasons.append(f"{code}:blocked({','.join(gates)})")

    if elig_scores:
        return f"{fam_id}: ELIGIBLE_OUTSCORED [{'; '.join(elig_scores)}]"
    return f"{fam_id}: GATE_BLOCKED [{'; '.join(blocked_reasons)}]"


def _all_expert_picks_gate_blocked(
    expert_fams: Set[str],
    eval_res: Dict[str, Any],
    programs_df: pd.DataFrame,
) -> bool:
    """Return True when every in-catalogue expert family has zero eligible programs (all gate-blocked)."""
    if not expert_fams:
        return False
    eligible_fams = {
        canonical_family(p["program_family_id"])
        for p in eval_res.get("eligible_programs", [])
    }
    return all(ef not in eligible_fams for ef in expert_fams)


def verify_disjoint_splits(dev_path: Path, holdout_path: Path) -> Tuple[int, int]:
    """Verify dev and holdout CSVs share zero student IDs (anti-leakage invariant)."""
    dev_df, _ = load_gold_tuning_safely(dev_path)
    holdout_df, _ = load_gold_tuning_safely(holdout_path)
    dev_id_col = {c.lower(): c for c in dev_df.columns}.get("student_id") or {c.lower(): c for c in dev_df.columns}.get("student")
    hold_id_col = {c.lower(): c for c in holdout_df.columns}.get("student_id") or {c.lower(): c for c in holdout_df.columns}.get("student")
    dev_ids = {str(v).strip() for v in dev_df[dev_id_col].dropna() if str(v).strip()}
    hold_ids = {str(v).strip() for v in holdout_df[hold_id_col].dropna() if str(v).strip()}
    overlap = sorted(dev_ids & hold_ids)
    if overlap:
        raise ValueError(
            f"DATA LEAKAGE DETECTED: {len(overlap)} overlapping student ID(s) between "
            f"{dev_path.name} and {holdout_path.name}: {overlap}"
        )
    return len(dev_ids), len(hold_ids)


def evaluate_gold_tuning(
    gold_path: Path,
    programs_df: pd.DataFrame,
    students_df: pd.DataFrame,
    split_label: str = "GOLD-SET",
    show_row_diagnostics: bool = True,
) -> Dict[str, Any]:
    print("=" * 78)
    print(f"PART 2: {split_label.upper()} EVALUATION ({gold_path.name})")
    print("=" * 78)
    print(f"Config Versions: {get_config_versions()}")

    configs = load_all_configs()
    recommender = CourseRecommender(programs_df, enable_logging=False)
    valid_families = {canonical_family(f) for f in programs_df["program_family_id"].dropna().unique()}

    gold_df, schema_mode = load_gold_tuning_safely(gold_path)
    cols_lower = {c.lower(): c for c in gold_df.columns}
    id_col = cols_lower.get("student_id") or cols_lower.get("student")
    students_by_id = {
        str(row["student_id"]).strip(): row for _, row in students_df.iterrows()
    }

    scored_rows: List[Dict[str, Any]] = []
    ooc_only_rows: List[Dict[str, Any]] = []
    ooc_partial_rows: List[Dict[str, Any]] = []

    for _, g_row in gold_df.iterrows():
        sid = str(g_row[id_col]).strip()
        if not sid or sid.lower() == "nan":
            continue
        student_row = students_by_id.get(sid, g_row)

        if schema_mode == "structured":
            fam_col = cols_lower["expert_pick_families"]
            ooc_col = cols_lower.get("expert_pick_out_of_catalogue")
            expert_fams, expects_no_match = parse_structured_family_list(g_row[fam_col], valid_families)
            ooc_raw = g_row[ooc_col] if ooc_col else None
            ooc_items = (
                [x.strip() for x in re.split(r"[;|,]+", str(ooc_raw)) if x.strip()]
                if (ooc_raw is not None and not pd.isna(ooc_raw) and str(ooc_raw).strip())
                else []
            )
            if ooc_items and not expert_fams:
                expects_no_match = False
        else:
            pick_col = cols_lower["expert pick"]
            expert_fams, ooc_items, expects_no_match = parse_raw_expert_pick(
                g_row[pick_col], programs_df, valid_families
            )

        eval_res = recommender.evaluate_student_recommendations(student_row, top_k=3)
        recs = eval_res["recommendations"]
        engine_fams = [canonical_family(r["program_family_id"]) for r in recs]
        engine_fam_set = set(engine_fams)
        engine_no_match = len(recs) == 0
        has_ineligible, has_near_dup = check_row_safety(student_row, eval_res, programs_df, configs)

        # Separate rows where ALL expert picks are out-of-catalogue (ignore in scoring metrics)
        if ooc_items and not expert_fams and not expects_no_match:
            ooc_only_rows.append(
                {
                    "student_id": sid,
                    "out_of_catalogue": ooc_items,
                    "engine_families": engine_fams,
                    "has_ineligible": has_ineligible,
                    "has_near_dup": has_near_dup,
                }
            )
            continue

        if ooc_items:
            ooc_partial_rows.append({"student_id": sid, "out_of_catalogue": ooc_items})

        hits = sum(1 for ef in expert_fams if ef in engine_fam_set)
        if expects_no_match:
            row_matched = engine_no_match
        else:
            row_matched = hits >= 1

        missed_fams = sorted(ef for ef in expert_fams if ef not in engine_fam_set)
        diagnoses = [diagnose_missed_family(mf, eval_res, programs_df) for mf in missed_fams]
        all_gate_blocked = (not expects_no_match) and _all_expert_picks_gate_blocked(
            expert_fams, eval_res, programs_df
        )

        scored_rows.append(
            {
                "student_id": sid,
                "designation": student_row.get("designation"),
                "current_program_code": student_row.get("current_program_code"),
                "experience_years": student_row.get("experience_years"),
                "derived_fields": eval_res["derived_fields"],
                "expert_families": sorted(expert_fams),
                "expects_no_match": expects_no_match,
                "engine_families": engine_fams,
                "engine_scores": [(canonical_family(r["program_family_id"]), r["score"]) for r in recs],
                "engine_no_match": engine_no_match,
                "expert_pick_count": len(expert_fams),
                "pick_hits": hits,
                "row_matched": row_matched,
                "all_expert_picks_gate_blocked": all_gate_blocked,
                "has_ineligible": has_ineligible,
                "has_near_dup": has_near_dup,
                "missed_diagnoses": diagnoses,
            }
        )

    n = len(scored_rows)
    total_picks = sum(r["expert_pick_count"] for r in scored_rows)
    total_hits = sum(r["pick_hits"] for r in scored_rows)
    rows_matched = sum(1 for r in scored_rows if r["row_matched"])
    feasible_rows = [r for r in scored_rows if not r["all_expert_picks_gate_blocked"]]
    n_feasible = len(feasible_rows)
    feasible_matched = sum(1 for r in feasible_rows if r["row_matched"])
    gate_blocked_label_count = n - n_feasible
    inelig = sum(1 for r in scored_rows if r["has_ineligible"])
    near_dup = sum(1 for r in scored_rows if r["has_near_dup"])
    no_match_count = sum(1 for r in scored_rows if r["engine_no_match"])

    match_rate = (rows_matched / n * 100.0) if n else 0.0
    feasible_match_rate = (feasible_matched / n_feasible * 100.0) if n_feasible else 0.0
    pick_rate = (total_hits / total_picks * 100.0) if total_picks else 0.0

    print(f"Schema detected: {schema_mode} | Scored rows: {n} | Out-of-catalogue-only rows excluded: {len(ooc_only_rows)}")
    print(f"\n--- {split_label.upper()} METRICS (FAMILY LEVEL, IN-CATALOGUE ONLY) ---")
    print(f"  Expert picks in engine top 3:              {total_hits}/{total_picks} ({pick_rate:.1f}%)")
    print(f"  Rows with >=1 family match (all rows):     {rows_matched}/{n} ({match_rate:.1f}%)")
    print(f"  Rows with >=1 family match (gate-feasible):{feasible_matched}/{n_feasible} ({feasible_match_rate:.1f}%) [excludes {gate_blocked_label_count} row(s) with gate-blocked labels]")
    print(f"  Ineligible-program-shown rate (target 0):  {inelig}/{n} ({(inelig / n * 100.0) if n else 0.0:.1f}%)")
    print(f"  Near-duplicate rate (target 0):            {near_dup}/{n} ({(near_dup / n * 100.0) if n else 0.0:.1f}%)")
    print(f"  Rows returning 'no strong match':          {no_match_count}/{n}")

    if ooc_only_rows or ooc_partial_rows:
        print("\n--- OUT-OF-CATALOGUE EXPERT PICKS (REPORTED SEPARATELY, IGNORED IN METRICS) ---")
        for r in ooc_only_rows:
            print(f"  [EXCLUDED FROM METRICS] {r['student_id']}: out_of_catalogue={r['out_of_catalogue']} | engine={r['engine_families']}")
        for r in ooc_partial_rows:
            print(f"  [OOC PICK IGNORED]      {r['student_id']}: ignored_ooc={r['out_of_catalogue']}")

    failed = [r for r in scored_rows if not r["row_matched"]]
    if show_row_diagnostics:
        print(f"\n--- FAILED ROWS DIAGNOSIS ({len(failed)}/{n}) ---")
        if not failed:
            print("  None! Every scored row matched at least one expert family (or expected no-strong-match).")
        for r in failed:
            df = r["derived_fields"]
            label_tag = " [ALL EXPERT PICKS GATE-BLOCKED]" if r["all_expert_picks_gate_blocked"] else ""
            print(
                f"\n  {r['student_id']} | {r['designation']} (exp={r['experience_years']}, curr={r['current_program_code']}){label_tag}\n"
                f"    Derived: fn={df['function']}, sen={df['seniority_level']} (title={df['title_seniority_level']}, cap={df['experience_seniority_cap']}), "
                f"completed_lvl={df['highest_completed_level']}\n"
                f"    Expert families: {r['expert_families'] or ['NO_STRONG_MATCH']}\n"
                f"    Engine top 3:    {r['engine_scores'] or ['NO_STRONG_MATCH']}"
            )
            for diag in r["missed_diagnoses"]:
                print(f"    Cause -> {diag}")
    else:
        print(
            f"\n--- PER-ROW DIAGNOSTICS SUPPRESSED ({len(failed)}/{n} missed rows) ---\n"
            "  Per-student holdout details are hidden by default to prevent overfitting to holdout rows.\n"
            "  Pass --reveal-holdout-details only for periodic formal audits."
        )

    return {
        "split": split_label,
        "path": str(gold_path),
        "n": n,
        "rows_matched": rows_matched,
        "match_rate": match_rate,
        "n_feasible": n_feasible,
        "feasible_matched": feasible_matched,
        "feasible_match_rate": feasible_match_rate,
        "gate_blocked_label_count": gate_blocked_label_count,
        "total_hits": total_hits,
        "total_picks": total_picks,
        "pick_rate": pick_rate,
        "ineligible": inelig,
        "near_dup": near_dup,
    }


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Run independent logic checks and evaluate against dev/holdout gold splits."
    )
    parser.add_argument(
        "--split",
        choices=("dev", "holdout", "both", "full"),
        default="dev",
        help="Which benchmark split to evaluate (default: dev -> data/gold_dev.csv).",
    )
    parser.add_argument(
        "--gold-set",
        type=str,
        default=None,
        help="Explicit path to a custom gold CSV (overrides --split).",
    )
    parser.add_argument(
        "--reveal-holdout-details",
        action="store_true",
        help="Show per-row failed diagnostics on holdout (hidden by default to prevent tuning leakage).",
    )
    args = parser.parse_args()

    # Always run and report the 6 independent logic checks BEFORE gold-set metrics
    logic_ok = run_logic_checks_first()

    programs_df = load_programs_data(clean=True, validate=True)
    students_df = load_students_data(clean=True)

    if args.gold_set:
        gold_path = Path(args.gold_set)
        if not gold_path.exists():
            print(f"ERROR: gold set not found at {gold_path}")
            sys.exit(1)
        evaluate_gold_tuning(gold_path, programs_df, students_df, split_label="CUSTOM GOLD-SET")
    elif args.split == "full":
        gold_path = next((c for c in DEFAULT_GOLD_SET_CANDIDATES if c.exists()), None)
        if gold_path is None:
            print("ERROR: gold_tuning.csv not found. Pass --gold-set <path>.")
            sys.exit(1)
        evaluate_gold_tuning(gold_path, programs_df, students_df, split_label="FULL GOLD-SET (ARCHIVE)")
    elif args.split == "dev":
        if DEFAULT_GOLD_DEV_PATH.exists():
            if DEFAULT_GOLD_HOLDOUT_PATH.exists():
                verify_disjoint_splits(DEFAULT_GOLD_DEV_PATH, DEFAULT_GOLD_HOLDOUT_PATH)
            evaluate_gold_tuning(
                DEFAULT_GOLD_DEV_PATH,
                programs_df,
                students_df,
                split_label="DEV SPLIT",
                show_row_diagnostics=True,
            )
        else:
            gold_path = next((c for c in DEFAULT_GOLD_SET_CANDIDATES if c.exists()), None)
            if gold_path is None:
                print("ERROR: Neither data/gold_dev.csv nor gold_tuning.csv found.")
                sys.exit(1)
            evaluate_gold_tuning(gold_path, programs_df, students_df, split_label="GOLD-SET")
    elif args.split == "holdout":
        if not DEFAULT_GOLD_HOLDOUT_PATH.exists():
            print("ERROR: data/gold_holdout.csv not found.")
            sys.exit(1)
        if DEFAULT_GOLD_DEV_PATH.exists():
            verify_disjoint_splits(DEFAULT_GOLD_DEV_PATH, DEFAULT_GOLD_HOLDOUT_PATH)
        evaluate_gold_tuning(
            DEFAULT_GOLD_HOLDOUT_PATH,
            programs_df,
            students_df,
            split_label="HOLDOUT SPLIT",
            show_row_diagnostics=args.reveal_holdout_details,
        )
    elif args.split == "both":
        if not (DEFAULT_GOLD_DEV_PATH.exists() and DEFAULT_GOLD_HOLDOUT_PATH.exists()):
            print("ERROR: Both data/gold_dev.csv and data/gold_holdout.csv are required for --split both.")
            sys.exit(1)
        n_dev, n_hold = verify_disjoint_splits(DEFAULT_GOLD_DEV_PATH, DEFAULT_GOLD_HOLDOUT_PATH)
        print(f"Split Integrity Check: PASSED (0 overlapping students between dev={n_dev} and holdout={n_hold})\n")
        dev_res = evaluate_gold_tuning(
            DEFAULT_GOLD_DEV_PATH,
            programs_df,
            students_df,
            split_label="DEV SPLIT",
            show_row_diagnostics=True,
        )
        print()
        hold_res = evaluate_gold_tuning(
            DEFAULT_GOLD_HOLDOUT_PATH,
            programs_df,
            students_df,
            split_label="HOLDOUT SPLIT",
            show_row_diagnostics=args.reveal_holdout_details,
        )
        gap_all = dev_res["match_rate"] - hold_res["match_rate"]
        gap_feas = dev_res["feasible_match_rate"] - hold_res["feasible_match_rate"]
        print("\n" + "=" * 78)
        print("DEV vs HOLDOUT GENERALIZATION SUMMARY")
        print("=" * 78)
        print(f"  All-rows match rate:      Dev={dev_res['match_rate']:.1f}% ({dev_res['rows_matched']}/{dev_res['n']}) | Holdout={hold_res['match_rate']:.1f}% ({hold_res['rows_matched']}/{hold_res['n']}) | Gap={gap_all:+.1f} pp")
        print(f"  Gate-feasible match rate: Dev={dev_res['feasible_match_rate']:.1f}% ({dev_res['feasible_matched']}/{dev_res['n_feasible']}) | Holdout={hold_res['feasible_match_rate']:.1f}% ({hold_res['feasible_matched']}/{hold_res['n_feasible']}) | Gap={gap_feas:+.1f} pp")
        print(f"  Safety (Ineligible/Dup):  Dev={dev_res['ineligible']}/{dev_res['near_dup']} | Holdout={hold_res['ineligible']}/{hold_res['near_dup']}")

    if not logic_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
