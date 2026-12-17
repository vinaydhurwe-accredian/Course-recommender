"""Data validation module to verify integrity, schemas, catalogue constraints, duplicates, and cross-references."""
import logging
import warnings
from typing import Any, Dict, List, Optional, Set, Tuple
import pandas as pd

from config import MIN_COMPLETION_PERCENTAGE, RECOMMENDATION_CONFIG
from src.data_loader import (
    annotate_student_eligibility,
    clean_column_names,
    get_recommendation_queue,
    normalize_career_track,
    normalize_target_function,
    standardize_program_code,
)

logger = logging.getLogger(__name__)

REQUIRED_PROGRAM_COLUMNS = [
    "program_code",
    "program_name",
    "program_summary",
    "institute",
    "program_family_id",
    "domain",
    "career_track",
    "target_function",
    "level_rank",
    "min_seniority_level",
    "minimum_experience_years",
    "qualification_level_min",
    "target_roles",
    "target_industries",
    "skills_covered",
    "duration",
]

ALLOWED_CAREER_TRACKS: Set[str] = {
    "management",
    "technology",
    "leadership",
    "technology_leadership",
}

ALLOWED_TARGET_FUNCTIONS: Set[str] = {
    "ai",
    "general_mgmt",
    "hr",
    "project_mgmt",
    "strategy",
    "technology",
    "finance",
    "operations",
    "innovation",
}

REQUIRED_NON_NULL_PROGRAM_FIELDS = [
    "program_code",
    "program_name",
    "institute",
    "program_family_id",
    "domain",
    "career_track",
    "target_function",
    "level_rank",
    "min_seniority_level",
]

REQUIRED_STUDENT_COLUMNS = [
    "student_id",
    "current_program_code",
    "enrollment_status",
    "completion_percentage",
    "qualification",
    "degree_name",
    "completion_year",
    "experience_years",
    "designation",
    "working_status",
    "current_industry",
    "previous_industry",
]


def validate_required_columns(
    df: pd.DataFrame, required_columns: List[str], dataset_name: str = "dataset"
) -> Tuple[bool, List[str]]:
    """Validate that all required columns are present in the DataFrame."""
    actual_cols = [str(col).strip() for col in df.columns]
    missing_cols = [col for col in required_columns if col not in actual_cols]
    errors = []
    if missing_cols:
        errors.append(f"Missing required columns in {dataset_name}: {missing_cols}")
    return len(errors) == 0, errors


def find_duplicate_program_codes(programs_df: pd.DataFrame) -> List[str]:
    """Identify duplicate programme codes in programs_df."""
    if "program_code" not in programs_df.columns or programs_df.empty:
        return []
    codes = programs_df["program_code"].dropna().apply(standardize_program_code).dropna()
    duplicates = codes[codes.duplicated(keep=False)].unique().tolist()
    return duplicates


def find_duplicate_student_ids(students_df: pd.DataFrame) -> List[str]:
    """Identify duplicate student IDs in students_df."""
    if "student_id" not in students_df.columns or students_df.empty:
        return []
    ids = students_df["student_id"].dropna().astype(str).str.strip()
    ids = ids[ids != ""]
    duplicates = ids[ids.duplicated(keep=False)].unique().tolist()
    return duplicates


def validate_programs_catalog(
    df: pd.DataFrame,
    raise_on_error: bool = True,
    emit_warnings: bool = True,
) -> Dict[str, Any]:
    """Strict catalogue validation run on load.

    Fails loudly (raises ValueError if `raise_on_error=True`) when:
    - Any required column is missing or dataset is empty
    - Duplicate or missing program_code
    - Required non-null fields are missing
    - career_track not in {technical, leadership, business_strategy, domain_specialist}
    - target_function not in {technology, hr, finance, operations, project_mgmt, general_mgmt}
    - level_rank, min_seniority_level, or max_seniority_level outside integer range 1..5
      or min_seniority_level > max_seniority_level
    - More than one distinct level_rank within a program_family_id

    Warns (does not fail) when:
    - minimum_experience_years is blank
    - qualification_level_min is blank
    """
    normalized_df = clean_column_names(df)
    errors: List[str] = []
    data_warnings: List[str] = []

    cols_ok, col_errors = validate_required_columns(
        normalized_df, REQUIRED_PROGRAM_COLUMNS, "programs catalogue"
    )
    errors.extend(col_errors)

    if normalized_df.empty:
        errors.append("Programs dataset is empty.")

    if cols_ok and not normalized_df.empty:
        dup_codes = find_duplicate_program_codes(normalized_df)
        if dup_codes:
            errors.append(f"Duplicate programme codes found in programs catalogue: {dup_codes}")

        for idx, row in normalized_df.iterrows():
            code_label = str(row.get("program_code") or f"Row_{idx}")

            # 1. Required non-null fields
            for field in REQUIRED_NON_NULL_PROGRAM_FIELDS:
                val = row.get(field)
                if pd.isna(val) or str(val).strip() == "":
                    errors.append(f"Program '{code_label}' is missing required field '{field}'.")

            # 2. Allowed career_track
            raw_track = row.get("career_track")
            if pd.notna(raw_track) and str(raw_track).strip() != "":
                norm_track = str(normalize_career_track(raw_track))
                if norm_track not in ALLOWED_CAREER_TRACKS:
                    errors.append(
                        f"Program '{code_label}' has invalid career_track '{raw_track}'. "
                        f"Allowed: {sorted(ALLOWED_CAREER_TRACKS)}."
                    )

            # 3. Allowed target_function
            raw_fn = row.get("target_function")
            if pd.notna(raw_fn) and str(raw_fn).strip() != "":
                norm_fn = str(normalize_target_function(raw_fn))
                if norm_fn not in ALLOWED_TARGET_FUNCTIONS:
                    errors.append(
                        f"Program '{code_label}' has invalid target_function '{raw_fn}'. "
                        f"Allowed: {sorted(ALLOWED_TARGET_FUNCTIONS)}."
                    )

            # 4. Integer range 1..5 for level_rank, min_seniority_level, and optional max_seniority_level
            parsed_nums: Dict[str, Optional[int]] = {}
            num_fields = ["level_rank", "min_seniority_level"]
            if "max_seniority_level" in normalized_df.columns:
                num_fields.append("max_seniority_level")
            else:
                parsed_nums["max_seniority_level"] = None
            for num_field in num_fields:
                raw_num = row.get(num_field)
                if pd.isna(raw_num) or str(raw_num).strip() == "":
                    parsed_nums[num_field] = None
                    continue
                try:
                    fval = float(raw_num)
                    if not fval.is_integer() or not (1 <= int(fval) <= 5):
                        errors.append(
                            f"Program '{code_label}' has out-of-range {num_field}={raw_num!r} (must be integer 1-5)."
                        )
                        parsed_nums[num_field] = None
                    else:
                        parsed_nums[num_field] = int(fval)
                except (ValueError, TypeError):
                    errors.append(
                        f"Program '{code_label}' has non-numeric {num_field}={raw_num!r} (must be integer 1-5)."
                    )
                    parsed_nums[num_field] = None

            if (
                parsed_nums["min_seniority_level"] is not None
                and parsed_nums["max_seniority_level"] is not None
                and parsed_nums["min_seniority_level"] > parsed_nums["max_seniority_level"]
            ):
                errors.append(
                    f"Program '{code_label}' has min_seniority_level ({parsed_nums['min_seniority_level']}) "
                    f"> max_seniority_level ({parsed_nums['max_seniority_level']})."
                )

            # 5. Data-quality warnings on blank minimum_experience_years or qualification_level_min
            raw_min_exp = row.get("minimum_experience_years")
            if pd.isna(raw_min_exp) or str(raw_min_exp).strip() == "":
                data_warnings.append(
                    f"DATA QUALITY WARNING: Program '{code_label}' has blank minimum_experience_years."
                )

            raw_qual = row.get("qualification_level_min")
            if pd.isna(raw_qual) or str(raw_qual).strip() == "":
                data_warnings.append(
                    f"DATA QUALITY WARNING: Program '{code_label}' has blank qualification_level_min."
                )

        # 6. Warn if level_rank, target_function, or career_track vary within a program_family_id
        if "program_family_id" in normalized_df.columns and "level_rank" in normalized_df.columns:
            valid_fam_rows = normalized_df.dropna(subset=["program_family_id", "level_rank"])
            for fam_id, group in valid_fam_rows.groupby("program_family_id"):
                ranks = sorted({int(float(v)) for v in group["level_rank"] if pd.notna(v)})
                if len(ranks) > 1:
                    data_warnings.append(
                        f"DATA QUALITY WARNING: Program family '{fam_id}' has multiple level_rank values: {ranks}."
                    )
                fns = sorted(
                    {
                        str(normalize_target_function(v))
                        for v in group["target_function"].dropna()
                        if str(v).strip()
                    }
                )
                if len(fns) > 1:
                    data_warnings.append(
                        f"DATA QUALITY WARNING: Program family '{fam_id}' has multiple target_function values: {fns}."
                    )
                trks = sorted(
                    {
                        str(normalize_career_track(v))
                        for v in group["career_track"].dropna()
                        if str(v).strip()
                    }
                )
                if len(trks) > 1:
                    data_warnings.append(
                        f"DATA QUALITY WARNING: Program family '{fam_id}' has multiple career_track values: {trks}."
                    )

    if emit_warnings:
        for msg in data_warnings:
            logger.warning(msg)

    if errors and raise_on_error:
        raise ValueError(
            "Program catalogue validation failed:\n- " + "\n- ".join(errors)
        )

    return {
        "is_valid": len(errors) == 0,
        "errors": errors,
        "warnings": data_warnings,
    }


def find_students_with_missing_program_in_catalog(
    students_df: pd.DataFrame,
    programs_df: pd.DataFrame,
    emit_warning: bool = True,
) -> List[Dict[str, Any]]:
    """Identify students whose current_program_code is not present in Programs.csv."""
    if (
        students_df.empty
        or "current_program_code" not in students_df.columns
        or "program_code" not in programs_df.columns
    ):
        return []

    valid_program_codes = set(
        programs_df["program_code"]
        .dropna()
        .apply(standardize_program_code)
        .dropna()
        .unique()
    )

    unmatched_records: List[Dict[str, Any]] = []
    for idx, row in students_df.iterrows():
        student_id = row.get("student_id", f"Row_{idx}")
        raw_code = row.get("current_program_code")
        clean_code = standardize_program_code(raw_code)

        if not clean_code or clean_code not in valid_program_codes:
            warning_msg = (
                f"WARNING: Student '{student_id}' has current_program_code "
                f"'{clean_code or 'MISSING'}' which is not present in the programme catalogue (Programs.csv). "
                "Programme details will not be assumed."
            )
            unmatched_records.append(
                {
                    "student_id": student_id,
                    "current_program_code": clean_code,
                    "warning": warning_msg,
                }
            )
            if emit_warning:
                warnings.warn(warning_msg, UserWarning, stacklevel=2)

    return unmatched_records


def find_incomplete_optional_student_records(students_df: pd.DataFrame) -> List[Dict[str, Any]]:
    """Identify student records that have missing optional fields without discarding them."""
    optional_cols = [
        "qualification",
        "degree_name",
        "completion_year",
        "experience_years",
        "designation",
        "working_status",
        "current_industry",
        "previous_industry",
    ]
    present_optional_cols = [c for c in optional_cols if c in students_df.columns]
    incomplete_records = []

    for idx, row in students_df.iterrows():
        missing_fields = [col for col in present_optional_cols if pd.isna(row.get(col))]
        if missing_fields:
            incomplete_records.append(
                {
                    "student_id": row.get("student_id", f"Row_{idx}"),
                    "missing_fields": missing_fields,
                }
            )

    return incomplete_records


def validate_programs_dataframe(df: pd.DataFrame) -> Tuple[bool, List[str]]:
    """Validate program DataFrame structure, required columns, allowed enums, and family consistency."""
    result = validate_programs_catalog(df, raise_on_error=False, emit_warnings=False)
    return result["is_valid"], result["errors"]


def validate_students_dataframe(df: pd.DataFrame) -> Tuple[bool, List[str]]:
    """Validate student DataFrame structure, required columns, and duplicate student IDs."""
    errors: List[str] = []
    cols_ok, col_errors = validate_required_columns(df, REQUIRED_STUDENT_COLUMNS, "students data")
    errors.extend(col_errors)

    if df.empty:
        errors.append("Students dataset is empty.")
        return False, errors

    if cols_ok:
        dup_ids = find_duplicate_student_ids(df)
        if dup_ids:
            errors.append(f"Duplicate student IDs found in students data: {dup_ids}")

        missing_id_count = int(df["student_id"].isna().sum())
        if missing_id_count > 0:
            errors.append(f"Found {missing_id_count} student row(s) with missing student_id.")

    return len(errors) == 0, errors


def validate_all_datasets(
    students_df: pd.DataFrame,
    programs_df: pd.DataFrame,
    min_completion_percentage: Optional[float] = None,
    emit_warning: bool = False,
) -> Dict[str, Any]:
    """Perform comprehensive validation across both student and program datasets."""
    if min_completion_percentage is None:
        min_completion_percentage = float(
            RECOMMENDATION_CONFIG.get("min_completion_threshold", MIN_COMPLETION_PERCENTAGE)
        )

    catalog_result = validate_programs_catalog(
        programs_df, raise_on_error=False, emit_warnings=emit_warning
    )
    programs_valid, program_errors = catalog_result["is_valid"], catalog_result["errors"]
    students_valid, student_errors = validate_students_dataframe(students_df)

    duplicate_program_codes = find_duplicate_program_codes(programs_df)
    duplicate_student_ids = find_duplicate_student_ids(students_df)

    unmatched_programs = find_students_with_missing_program_in_catalog(
        students_df, programs_df, emit_warning=emit_warning
    )
    incomplete_student_records = find_incomplete_optional_student_records(students_df)

    annotated_students = annotate_student_eligibility(
        students_df, min_completion_percentage=min_completion_percentage
    )
    eligible_queue = get_recommendation_queue(
        students_df, min_completion_percentage=min_completion_percentage
    )

    warnings_list: List[str] = list(catalog_result["warnings"]) + [
        item["warning"] for item in unmatched_programs
    ]
    if incomplete_student_records:
        for rec in incomplete_student_records:
            warnings_list.append(
                f"INFO/WARNING: Student '{rec['student_id']}' has incomplete optional fields "
                f"{rec['missing_fields']} (record retained)."
            )

    status_counts = (
        students_df["enrollment_status"].value_counts(dropna=False).to_dict()
        if "enrollment_status" in students_df.columns
        else {}
    )

    return {
        "is_valid": programs_valid and students_valid,
        "programs_valid": programs_valid,
        "students_valid": students_valid,
        "program_errors": program_errors,
        "student_errors": student_errors,
        "catalog_warnings": catalog_result["warnings"],
        "total_programs": len(programs_df),
        "total_students": len(students_df),
        "duplicate_program_codes": duplicate_program_codes,
        "duplicate_student_ids": duplicate_student_ids,
        "unmatched_student_programs": unmatched_programs,
        "incomplete_optional_students": incomplete_student_records,
        "enrollment_status_counts": status_counts,
        "min_completion_threshold": min_completion_percentage,
        "eligible_students_count": len(eligible_queue),
        "ineligible_students_count": len(students_df) - len(eligible_queue),
        "eligible_queue_df": eligible_queue,
        "annotated_students_df": annotated_students,
        "warnings": warnings_list,
    }
