"""PII-free structured recommendation audit logging for ProgramMatch AI.

Logs student_id (NEVER plaintext email or other PII), UTC timestamp, config versions,
derived student fields, all eligible programs with scores and factor breakdowns,
top recommendations shown, and per-program eligibility gate removal reasons.
"""
from __future__ import annotations

import hashlib
import json
import logging
import re
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Dict, List, Optional

from config import RECOMMENDATION_LOG_FILE

logger = logging.getLogger(__name__)

EMAIL_REGEX = re.compile(r"[A-Za-z0-9._%+-]+@[A-Za-z0-9.-]+\.[A-Za-z]{2,}")


def safe_student_identifier(
    student_id: Optional[str], email: Optional[str] = None
) -> str:
    """Return a non-PII student identifier.

    Uses student_id whenever available (as long as it is not an email).
    If only an email is available, hashes it with SHA-256 so plaintext email is never logged.
    """
    if student_id:
        sid = str(student_id).strip()
        if sid and not EMAIL_REGEX.search(sid):
            return sid
    if email:
        digest = hashlib.sha256(str(email).strip().lower().encode("utf-8")).hexdigest()[:12]
        return f"ANON_{digest}"
    return "UNKNOWN"


def _scrub_emails(obj: Any) -> Any:
    """Recursively scrub any accidental email strings before writing a log record."""
    if isinstance(obj, str):
        return EMAIL_REGEX.sub("[REDACTED_EMAIL]", obj)
    if isinstance(obj, dict):
        cleaned: Dict[str, Any] = {}
        for k, v in obj.items():
            if "email" in str(k).lower():
                continue
            cleaned[k] = _scrub_emails(v)
        return cleaned
    if isinstance(obj, list):
        return [_scrub_emails(item) for item in obj]
    return obj


def build_recommendation_log_entry(
    student_id: str,
    config_versions: Dict[str, str],
    derived_fields: Dict[str, Any],
    eligible_programs: List[Dict[str, Any]],
    top_recommendations: List[Dict[str, Any]],
    gate_removals: Dict[str, List[Dict[str, Any]]],
    data_quality_warnings: Optional[List[str]] = None,
    near_ties: Optional[List[Dict[str, Any]]] = None,
) -> Dict[str, Any]:
    """Build a structured, PII-free recommendation log dictionary."""
    eligible_summary = [
        {
            "program_code": p["program_code"],
            "program_family_id": p["program_family_id"],
            "score": p["score"],
            "factor_breakdown": p["factor_breakdown"],
        }
        for p in eligible_programs
    ]

    top_shown = [
        {
            "rank": r.get("rank"),
            "program_family_id": r["program_family_id"],
            "program_family_display": r["program_family_display"],
            "program_code": r["program_code"],
            "program_name": r["program_name"],
            "institute_alternatives": [
                alt["institute"] for alt in r.get("institute_alternatives", [])
            ],
            "score": r["score"],
            "factor_breakdown": r["factor_breakdown"],
        }
        for r in top_recommendations
    ]

    entry = {
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "student_id": safe_student_identifier(student_id),
        "config_versions": dict(config_versions),
        "derived_fields": dict(derived_fields),
        "eligible_programs": eligible_summary,
        "top_3_shown": top_shown,
        "no_strong_match": len(top_shown) == 0,
        "near_ties": list(near_ties or []),
        "gate_removals": gate_removals,
        "data_quality_warnings": list(data_quality_warnings or []),
    }
    return _scrub_emails(entry)


def log_recommendation_event(
    entry: Dict[str, Any],
    log_path: Optional[Path] = None,
) -> Path:
    """Append a structured JSONL recommendation event to disk without PII."""
    target = Path(log_path) if log_path is not None else RECOMMENDATION_LOG_FILE
    target.parent.mkdir(parents=True, exist_ok=True)
    safe_entry = _scrub_emails(entry)
    serialized = json.dumps(safe_entry, ensure_ascii=False, default=str)
    with target.open("a", encoding="utf-8") as fh:
        fh.write(serialized + "\n")
    logger.info(
        "Logged recommendation event for student_id=%s (top_shown=%d, eligible=%d)",
        safe_entry.get("student_id"),
        len(safe_entry.get("top_3_shown", [])),
        len(safe_entry.get("eligible_programs", [])),
    )
    return target
