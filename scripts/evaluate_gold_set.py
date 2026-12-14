"""Evaluation script for ProgramMatch AI:
1. Runs the 6 independent logic-check tests first and reports pass/fail results.
2. Evaluates against gold_tuning.csv (or --gold-set <path>) at family level using
   expert_pick_families, ignoring expert_pick_out_of_catalogue in scoring metrics
   (reported separately), and NEVER reading any engine_pick or rating columns.
3. Prints detailed root-cause diagnostics (gate block vs outscored vs missing data)
   for every failed row so issues are diagnosed before tuning any config.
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
    (r"\biith-epdti\b|\bepdti\b|design\s+thinking", "FAM_DESIGN_THINKING"),
    (r"\bdhrl\b|digital\s+hr", "FAM_DHRL"),
    (r"\bshrl\b|strategic\s+hr", "FAM_SHRL"),
    (r"\bepgaai\b|\bepgail\b|genai\s*&\s*agentic\s*ai|genai\s+agentic\s+ai", "FAM_EPGAAI"),
    (r"\biimv-eagl\b|\bgal-c1\b|genai\s+for\s+business\s+leaders|genai\s+for\s+leaders", "FAM_GENAI_LEADERS"),
    (r"\beplai\b|\blai-c1\b|leadership\s+with\s+ai|ai\s+leadership", "FAM_EPLAI"),
    (r"\bacpail\b|\bpcail\b|ai\s+for\s+leaders|spjain\s+ai", "FAM_AI_FOR_LEADERS"),
    (r"\biith-spm\b|\biiml-epspml\b|\bspm&l\b|\bspmt\b|strategic\s+project", "FAM_SPM"),
    (r"\biimv-eppmt\b|\beppmt\b|\biitk\s+pmt\b", "FAM_EPPMT"),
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
    # If all level-2 technical AI programs share FAM_AI_LEADERS in the live catalogue:
    if can in {"FAM_EPLAI", "FAM_EPGAAI", "FAM_GENAI_LEADERS", "FAM_AI_FOR_LEADERS", "FAM_Leadership_with_Ai"}:
        ai_rows = programs_df[
            (programs_df["career_track"] == "technical") & (programs_df["level_rank"] == 2)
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
        if rec.get("career_track") == "technical":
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


def evaluate_gold_tuning(
    gold_path: Path,
    programs_df: pd.DataFrame,
    students_df: pd.DataFrame,
) -> None:
    print("=" * 78)
    print(f"PART 2: GOLD-SET EVALUATION ({gold_path.name})")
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
                "has_ineligible": has_ineligible,
                "has_near_dup": has_near_dup,
                "missed_diagnoses": diagnoses,
            }
        )

    n = len(scored_rows)
    total_picks = sum(r["expert_pick_count"] for r in scored_rows)
    total_hits = sum(r["pick_hits"] for r in scored_rows)
    rows_matched = sum(1 for r in scored_rows if r["row_matched"])
    inelig = sum(1 for r in scored_rows if r["has_ineligible"])
    near_dup = sum(1 for r in scored_rows if r["has_near_dup"])
    no_match_count = sum(1 for r in scored_rows if r["engine_no_match"])

    print(f"Schema detected: {schema_mode} | Scored rows: {n} | Out-of-catalogue-only rows excluded: {len(ooc_only_rows)}")
    print("\n--- GOLD-SET METRICS (FAMILY LEVEL, IN-CATALOGUE ONLY) ---")
    print(f"  Expert picks in engine top 3:            {total_hits}/{total_picks} ({(total_hits / total_picks * 100.0) if total_picks else 0.0:.1f}%)")
    print(f"  Rows with >=1 family match (or no-match): {rows_matched}/{n} ({(rows_matched / n * 100.0) if n else 0.0:.1f}%)")
    print(f"  Ineligible-program-shown rate (target 0): {inelig}/{n} ({(inelig / n * 100.0) if n else 0.0:.1f}%)")
    print(f"  Near-duplicate rate (target 0):           {near_dup}/{n} ({(near_dup / n * 100.0) if n else 0.0:.1f}%)")
    print(f"  Rows returning 'no strong match':         {no_match_count}/{n}")

    if ooc_only_rows or ooc_partial_rows:
        print("\n--- OUT-OF-CATALOGUE EXPERT PICKS (REPORTED SEPARATELY, IGNORED IN METRICS) ---")
        for r in ooc_only_rows:
            print(f"  [EXCLUDED FROM METRICS] {r['student_id']}: out_of_catalogue={r['out_of_catalogue']} | engine={r['engine_families']}")
        for r in ooc_partial_rows:
            print(f"  [OOC PICK IGNORED]      {r['student_id']}: ignored_ooc={r['out_of_catalogue']}")

    failed = [r for r in scored_rows if not r["row_matched"]]
    print(f"\n--- FAILED ROWS DIAGNOSIS ({len(failed)}/{n}) ---")
    if not failed:
        print("  None! Every scored row matched at least one expert family (or expected no-strong-match).")
    for r in failed:
        df = r["derived_fields"]
        print(
            f"\n  {r['student_id']} | {r['designation']} (exp={r['experience_years']}, curr={r['current_program_code']})\n"
            f"    Derived: fn={df['function']}, sen={df['seniority_level']} (title={df['title_seniority_level']}, cap={df['experience_seniority_cap']}), "
            f"completed_lvl={df['highest_completed_level']}\n"
            f"    Expert families: {r['expert_families'] or ['NO_STRONG_MATCH']}\n"
            f"    Engine top 3:    {r['engine_scores'] or ['NO_STRONG_MATCH']}"
        )
        for diag in r["missed_diagnoses"]:
            print(f"    Cause -> {diag}")


def main() -> None:
    parser = argparse.ArgumentParser(description="Run independent logic checks and evaluate against gold_tuning.csv.")
    parser.add_argument("--gold-set", type=str, default=None, help="Path to gold_tuning.csv")
    args = parser.parse_args()

    # Always run and report the 6 independent logic checks BEFORE gold-set metrics
    logic_ok = run_logic_checks_first()

    programs_df = load_programs_data(clean=True, validate=True)
    students_df = load_students_data(clean=True)

    gold_path: Optional[Path] = Path(args.gold_set) if args.gold_set else None
    if gold_path is None:
        for cand in DEFAULT_GOLD_SET_CANDIDATES:
            if cand.exists():
                gold_path = cand
                break

    if gold_path is None or not gold_path.exists():
        print("ERROR: gold_tuning.csv not found. Pass --gold-set <path>.")
        sys.exit(1)

    evaluate_gold_tuning(gold_path, programs_df, students_df)
    if not logic_ok:
        sys.exit(1)


if __name__ == "__main__":
    main()
