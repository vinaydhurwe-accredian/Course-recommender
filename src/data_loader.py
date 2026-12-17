"""Data loading and cleaning module for student and program datasets."""
import logging
import re
from pathlib import Path
from typing import Any, List, Optional, Tuple
import pandas as pd

from config import (
    PROGRAMS_FILE,
    PROGRAMS_LOWER_FALLBACK_FILE,
    STUDENTS_FILE,
    STUDENTS_DATA_FALLBACK_FILE,
    MIN_COMPLETION_PERCENTAGE,
    RECOMMENDATION_CONFIG,
)

logger = logging.getLogger(__name__)


ENROLLMENT_STATUS_MAP = {
    "completed": "completed",
    "complete": "completed",
    "done": "completed",
    "graduated": "completed",
    "in_progress": "in_progress",
    "in progress": "in_progress",
    "in-progress": "in_progress",
    "ongoing": "in_progress",
    "active": "in_progress",
    "enrolled": "in_progress",
    "withdrawn": "withdrawn",
    "withdraw": "withdrawn",
    "dropped": "withdrawn",
    "cancelled": "withdrawn",
    "canceled": "withdrawn",
}

CANONICAL_PROGRAM_COLUMN_ALIASES = {
    "target_function": "target_function",
    "target function": "target_function",
    "max_seniority_level": "max_seniority_level",
    "max_seniority level": "max_seniority_level",
    "max seniority level": "max_seniority_level",
    "min_seniority_level": "min_seniority_level",
    "min_seniority level": "min_seniority_level",
    "min seniority level": "min_seniority_level",
}

CANONICAL_CAREER_TRACK_ALIASES = {
    "management": "management",
    "business_strategy": "management",
    "business strategy": "management",
    "domain_specialist": "management",
    "domain specialist": "management",
    "technology": "technology",
    "technical": "technology",
    "leadership": "leadership",
    "technology_leadership": "technology_leadership",
    "technical_leadership": "technology_leadership",
    "technology and leadership": "technology_leadership",
    "technology & leadership": "technology_leadership",
    "tech_leadership": "technology_leadership",
}

CANONICAL_TARGET_FUNCTION_ALIASES = {
    "ai": "ai",
    "general management": "general_mgmt",
    "general_management": "general_mgmt",
    "general_mgmt": "general_mgmt",
    "hr": "hr",
    "project management": "project_mgmt",
    "project_management": "project_mgmt",
    "project_mgmt": "project_mgmt",
    "strategy": "strategy",
    "technology": "technology",
    "finance": "finance",
    "operations": "operations",
    "innovation": "innovation",
}


def normalize_career_track(value: object) -> Any:
    """Normalize career_track into one of the 4 canonical tracks when recognized."""
    if pd.isna(value) or value is None:
        return pd.NA
    raw = re.sub(r"\s+", " ", str(value).strip().rstrip(";,").strip().lower())
    if not raw:
        return pd.NA
    return CANONICAL_CAREER_TRACK_ALIASES.get(raw, raw)


def normalize_target_function(value: object) -> Any:
    """Normalize target_function into one of the canonical program target functions."""
    if pd.isna(value) or value is None:
        return pd.NA
    raw = re.sub(r"\s+", " ", str(value).strip().rstrip(";,").strip().lower())
    if not raw:
        return pd.NA
    return CANONICAL_TARGET_FUNCTION_ALIASES.get(raw, raw)


def get_programs_csv_path() -> Path:
    """Resolve the program catalogue CSV path (supports Programs.csv and programs.csv)."""
    if PROGRAMS_FILE.exists():
        return PROGRAMS_FILE
    if PROGRAMS_LOWER_FALLBACK_FILE.exists():
        return PROGRAMS_LOWER_FALLBACK_FILE
    return PROGRAMS_FILE


def get_students_csv_path() -> Path:
    """Resolve the student CSV path, supporting both students.csv and students_data.csv."""
    if STUDENTS_FILE.exists():
        return STUDENTS_FILE
    if STUDENTS_DATA_FALLBACK_FILE.exists():
        return STUDENTS_DATA_FALLBACK_FILE
    return STUDENTS_FILE


def clean_column_names(df: pd.DataFrame) -> pd.DataFrame:
    """Trim whitespace from column names and normalize known catalogue header variants."""
    df = df.copy()
    cleaned_cols: List[str] = []
    for col in df.columns:
        raw = str(col).strip()
        key = re.sub(r"\s+", " ", raw.lower())
        canonical = CANONICAL_PROGRAM_COLUMN_ALIASES.get(key)
        if canonical:
            cleaned_cols.append(canonical)
        else:
            cleaned_cols.append(raw)
    df.columns = cleaned_cols
    return df


def clean_text_values(df: pd.DataFrame) -> pd.DataFrame:
    """Strip leading and trailing whitespace from all string/object columns and normalize empty strings to NA."""
    df = df.copy()
    for col in df.columns:
        if pd.api.types.is_object_dtype(df[col]) or pd.api.types.is_string_dtype(df[col]):
            df[col] = df[col].apply(
                lambda x: x.strip() if isinstance(x, str) else x
            )
            df[col] = df[col].replace({"": pd.NA, "nan": pd.NA, "None": pd.NA, "null": pd.NA})
    return df


def standardize_program_code(code: object) -> Optional[str]:
    """Standardize a programme code by trimming spaces and normalizing internal whitespace."""
    if pd.isna(code):
        return None
    cleaned = re.sub(r"\s+", " ", str(code).strip())
    return cleaned if cleaned else None


def standardize_program_codes_series(series: pd.Series) -> pd.Series:
    """Standardize a pandas Series of programme codes."""
    return series.apply(standardize_program_code)


def parse_enrollment_status_and_pct(
    status_val: Any, pct_val: Any = None
) -> Tuple[Optional[str], Optional[float]]:
    """Parse enrollment status and optional completion %.

    Handles both separate columns (status='in_progress', pct=82) and combined strings
    such as 'completed (100%)' or 'in_progress (82%)'.
    """
    parsed_pct: Optional[float] = None
    if pct_val is not None and pd.notna(pct_val):
        try:
            parsed_pct = float(str(pct_val).strip().rstrip("%"))
        except (ValueError, TypeError):
            parsed_pct = None

    if status_val is None or pd.isna(status_val):
        return None, parsed_pct

    raw_str = str(status_val).strip()
    if not raw_str:
        return None, parsed_pct

    # Check for embedded percentage like 'in_progress (82%)' or 'completed (100%)'
    m = re.search(r"\(\s*(\d+(?:\.\d+)?)\s*%?\s*\)", raw_str)
    if m:
        if parsed_pct is None:
            try:
                parsed_pct = float(m.group(1))
            except ValueError:
                pass
        raw_str = re.sub(r"\(\s*\d+(?:\.\d+)?\s*%?\s*\)", "", raw_str).strip()

    norm_status = standardize_enrollment_status(raw_str)
    if norm_status == "completed" and parsed_pct is None:
        parsed_pct = 100.0
    return norm_status, parsed_pct


def standardize_enrollment_status(status: object) -> Optional[str]:
    """Standardize enrollment_status values such as 'completed', 'in_progress', and 'withdrawn'."""
    if pd.isna(status):
        return None
    raw = re.sub(r"\(\s*\d+(?:\.\d+)?\s*%?\s*\)", "", str(status))
    raw = re.sub(r"\s+", " ", raw.strip().lower())
    if not raw:
        return None
    if raw in ENROLLMENT_STATUS_MAP:
        return ENROLLMENT_STATUS_MAP[raw]
    normalized_underscores = raw.replace(" ", "_").replace("-", "_")
    return ENROLLMENT_STATUS_MAP.get(normalized_underscores, normalized_underscores)


def parse_multi_value_field(value: object) -> List[str]:
    """Parse fields containing multiple values separated by '|', ';', or ',' into a clean list of strings."""
    if pd.isna(value) or value is None:
        return []
    if isinstance(value, list):
        return [str(v).strip() for v in value if str(v).strip()]
    text = str(value).strip()
    if not text:
        return []

    if "|" in text or ";" in text:
        parts = re.split(r"[|;]+", text)
    else:
        parts = re.split(r",(?![^()]*\))", text)

    cleaned_parts: List[str] = []
    for part in parts:
        item = part.strip()
        if item and item not in cleaned_parts:
            cleaned_parts.append(item)
    return cleaned_parts


STANDALONE_TOOL_ITEMS = {
    "chatgpt",
    "claude",
    "gemini",
    "notebooklm",
    "perplexity",
    "gamma",
    "airtable",
    "sora",
    "copilot",
    "copilot studio",
    "excel",
    "power bi",
    "zapier",
    "n8n",
    "knime",
    "alteryx",
    "lovable",
    "langchain",
    "langchain lite",
    "crewai",
    "dify",
    "hugging face",
    "openrouter",
    "google colab",
    "cursor",
    "bubble",
    "jasper",
    "python",
    "keras",
    "tensorflow",
}


def parse_normalized_skills(value: object) -> List[str]:
    """Normalize skills_covered by splitting on ';', '|' or ',', lowercasing, and dropping
    'Tools:' clauses as well as standalone tool-name items before overlap computation."""
    if pd.isna(value) or value is None:
        return []
    if isinstance(value, list):
        raw_items = [str(v) for v in value]
    else:
        text = str(value).strip()
        if not text:
            return []
        # Split on ';' or '|' first so a 'Tools: a, b, c' clause is dropped as a whole before any comma split
        if ";" in text or "|" in text:
            raw_items = re.split(r"[;|]+", text)
        else:
            raw_items = re.split(r",(?![^()]*\))", text)

    normalized: List[str] = []
    seen = set()
    for item in raw_items:
        cleaned = re.sub(r"\s+", " ", item.strip().lower())
        if not cleaned or cleaned.startswith("tools:"):
            continue
        if cleaned in STANDALONE_TOOL_ITEMS or re.match(r"^\d+\+?\s*(?:genai\s+)?tools$", cleaned):
            continue
        if cleaned not in seen:
            seen.add(cleaned)
            normalized.append(cleaned)
    return normalized


def normalize_pipe_separated_string(value: object) -> Optional[str]:
    """Normalize a multi-value string into a canonical '|'-separated string."""
    items = parse_multi_value_field(value)
    return " | ".join(items) if items else None


def _extract_leading_number(val: object) -> object:
    """Extract a leading numeric value from strings like '5+', '8+ years', or '3.5 yrs'."""
    if pd.isna(val) or val is None:
        return pd.NA
    if isinstance(val, (int, float)):
        return val
    text = str(val).strip()
    if not text:
        return pd.NA
    m = re.match(r"^(\d+(?:\.\d+)?)\s*(?:\+)?\s*(?:years?|yrs?)?$", text, flags=re.IGNORECASE)
    if m:
        return float(m.group(1))
    return val


def convert_numeric_columns(df: pd.DataFrame, numeric_cols: List[str]) -> pd.DataFrame:
    """Convert specified columns to numeric types gracefully without crashing on invalid or missing values."""
    df = df.copy()
    for col in numeric_cols:
        if col in df.columns:
            series = df[col]
            if col in ("minimum_experience_years", "maximum_experience_years"):
                series = series.apply(_extract_leading_number)
            df[col] = pd.to_numeric(series, errors="coerce")
    return df


def clean_programs_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and standardize the programs DataFrame."""
    df = clean_column_names(df)
    df = clean_text_values(df)

    # Drop completely empty rows (where all columns are NA)
    df = df.dropna(how="all").reset_index(drop=True)

    if "program_code" in df.columns:
        df["program_code"] = standardize_program_codes_series(df["program_code"])
        if "program_name" in df.columns:
            df = df.dropna(subset=["program_code", "program_name"], how="all").reset_index(drop=True)

    # Convert numerical fields
    numeric_cols = [
        "level_rank",
        "min_seniority_level",
        "max_seniority_level",
        "minimum_experience_years",
        "maximum_experience_years",
    ]
    df = convert_numeric_columns(df, numeric_cols)

    # Normalize career_track and target_function into canonical taxonomy values
    if "career_track" in df.columns:
        df["career_track"] = df["career_track"].apply(normalize_career_track)
    if "target_function" in df.columns:
        df["target_function"] = df["target_function"].apply(normalize_target_function)

    # Multi-value parsed lists
    multi_value_cols = ["target_roles", "target_industries", "skills_covered", "domain"]
    for col in multi_value_cols:
        if col in df.columns:
            df[f"{col}_list"] = df[col].apply(parse_multi_value_field)

    if "skills_covered" in df.columns:
        df["skills_normalized"] = df["skills_covered"].apply(parse_normalized_skills)

    return df


def clean_students_dataframe(df: pd.DataFrame) -> pd.DataFrame:
    """Clean and standardize the students DataFrame without discarding incomplete optional records."""
    df = clean_column_names(df)
    df = clean_text_values(df)

    # Drop only completely blank rows (all columns NA)
    df = df.dropna(how="all").reset_index(drop=True)

    if "student_id" in df.columns:
        df["student_id"] = df["student_id"].apply(
            lambda x: str(x).strip() if pd.notna(x) and str(x).strip() else None
        )

    if "current_program_code" in df.columns:
        df["current_program_code"] = standardize_program_codes_series(df["current_program_code"])

    if "enrollment_status" in df.columns:
        has_pct_col = "completion_percentage" in df.columns
        statuses: List[Optional[str]] = []
        pcts: List[Optional[float]] = []
        for idx, row in df.iterrows():
            st_val, pct_val = parse_enrollment_status_and_pct(
                row.get("enrollment_status"),
                row.get("completion_percentage") if has_pct_col else None,
            )
            statuses.append(st_val)
            pcts.append(pct_val)
        df["enrollment_status"] = statuses
        df["completion_percentage"] = pcts

    # Convert numerical fields
    numeric_cols = ["completion_percentage", "completion_year", "experience_years"]
    df = convert_numeric_columns(df, numeric_cols)

    student_multi_cols = ["current_industry", "previous_industry", "designation"]
    for col in student_multi_cols:
        if col in df.columns:
            df[f"{col}_list"] = df[col].apply(parse_multi_value_field)

    return df


def is_student_eligible_for_recommendation(
    student_row: pd.Series,
    min_completion_percentage: Optional[float] = None,
) -> bool:
    """Determine if a single student record is eligible for the recommendation queue.

    Rules:
    - Do not recommend courses to withdrawn students.
    - Eligible when enrollment_status is 'completed', OR
    - enrollment_status is 'in_progress' AND completion_percentage >= min_completion_percentage (default 80%).
    """
    if min_completion_percentage is None:
        min_completion_percentage = float(
            RECOMMENDATION_CONFIG.get("min_completion_threshold", MIN_COMPLETION_PERCENTAGE)
        )

    status, comp_pct = parse_enrollment_status_and_pct(
        student_row.get("enrollment_status"),
        student_row.get("completion_percentage"),
    )
    if not status or status == "withdrawn":
        return False

    if status == "completed":
        return True

    if status == "in_progress":
        if comp_pct is None or pd.isna(comp_pct):
            return False
        try:
            return float(comp_pct) >= min_completion_percentage
        except (ValueError, TypeError):
            return False

    return False


def get_recommendation_queue(
    students_df: pd.DataFrame,
    min_completion_percentage: Optional[float] = None,
) -> pd.DataFrame:
    """Filter and return the DataFrame of students eligible for the recommendation queue."""
    if min_completion_percentage is None:
        min_completion_percentage = float(
            RECOMMENDATION_CONFIG.get("min_completion_threshold", MIN_COMPLETION_PERCENTAGE)
        )

    if students_df.empty:
        return students_df.copy()

    mask = students_df.apply(
        lambda row: is_student_eligible_for_recommendation(
            row, min_completion_percentage=min_completion_percentage
        ),
        axis=1,
    )
    return students_df[mask].copy().reset_index(drop=True)


def annotate_student_eligibility(
    students_df: pd.DataFrame,
    min_completion_percentage: Optional[float] = None,
) -> pd.DataFrame:
    """Return a copy of students_df with `is_eligible` and `eligibility_reason` columns."""
    if min_completion_percentage is None:
        min_completion_percentage = float(
            RECOMMENDATION_CONFIG.get("min_completion_threshold", MIN_COMPLETION_PERCENTAGE)
        )

    df = students_df.copy()
    eligible_flags = []
    reasons = []

    for _, row in df.iterrows():
        status, comp_pct = parse_enrollment_status_and_pct(
            row.get("enrollment_status"),
            row.get("completion_percentage"),
        )

        if status == "withdrawn":
            eligible_flags.append(False)
            reasons.append("Withdrawn students are excluded from recommendations.")
        elif status == "completed":
            eligible_flags.append(True)
            reasons.append("Eligible (Completed current programme).")
        elif status == "in_progress":
            if comp_pct is not None and pd.notna(comp_pct) and float(comp_pct) >= min_completion_percentage:
                eligible_flags.append(True)
                reasons.append(
                    f"Eligible (In progress with {float(comp_pct):.0f}% >= {min_completion_percentage:.0f}% threshold)."
                )
            else:
                pct_str = f"{float(comp_pct):.0f}%" if comp_pct is not None and pd.notna(comp_pct) else "missing"
                eligible_flags.append(False)
                reasons.append(
                    f"In progress completion ({pct_str}) is below {min_completion_percentage:.0f}% threshold."
                )
        else:
            eligible_flags.append(False)
            reasons.append(f"Unrecognized or missing enrollment status: {status!r}.")

    df["is_eligible"] = eligible_flags
    df["eligibility_reason"] = reasons
    return df


def load_programs_data(
    file_path: Optional[Path] = None,
    clean: bool = True,
    validate: bool = True,
) -> pd.DataFrame:
    """Load programs CSV into a pandas DataFrame, clean/standardize, and validate catalogue rules.

    When `validate=True` (default), fails loudly with ValueError if required columns or allowed
    domain values are invalid, and logs data-quality warnings for blank minimum_experience_years
    or qualification_level_min.
    """
    path = Path(file_path) if file_path else get_programs_csv_path()
    if not path.exists():
        raise FileNotFoundError(f"Programs data file not found at: {path}")
    df = pd.read_csv(path)
    if clean:
        df = clean_programs_dataframe(df)
    if validate:
        from src.data_validator import validate_programs_catalog

        validate_programs_catalog(df, raise_on_error=True, emit_warnings=True)
    return df


def load_students_data(file_path: Optional[Path] = None, clean: bool = True) -> pd.DataFrame:
    """Load students CSV into a pandas DataFrame and optionally clean/standardize it."""
    path = Path(file_path) if file_path else get_students_csv_path()
    if not path.exists():
        raise FileNotFoundError(f"Students data file not found at: {path}")
    df = pd.read_csv(path)
    if clean:
        df = clean_students_dataframe(df)
    return df
