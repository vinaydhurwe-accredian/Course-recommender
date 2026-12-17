# ProgramMatch AI — Project Changelog

A chronological log of all major changes made to the Course Recommendation App from the start.

---

## [v3.0.2] — 2026-12-17 — Weighted Score Breakdown UI Redesign
- **Redesigned 5-Factor Score Breakdown Cards** (`src/ui_components.py`, `assets/styles.css`):
  - Added clean header rows with factor title + non-wrapping weight pill (`33.3 pts`, `27.8 pts`, etc.), fixing line-wrap misalignment on `3. Seniority & Experience`.
  - Updated primary display to lead with weighted points earned (e.g., `26.7 / 33.3 pts (80%)`) so all 5 boxes visibly sum to the total Match Score.
  - Added a 1-line factual signal beneath each score (function mapping, career-track transition, seniority/experience requirement, completed→target level step).
  - Made all 5 cards equal-height flex columns with bottom-aligned progress bars.
- **Fixed 5th Box (`Goal & Industry`) Never Appearing Empty**:
  - When `goal_text` is provided: displays active `10.0 pts` weight, earned points, percentage bar, and `"Goal active · Industry: <status>"`.
  - When `goal_text` is blank: displays the actual **Industry Fit** (`Industry: Matched / Neutral / Low Match` with percentage bar) plus `"10 pts → 1–4"` pill and `"No goal text — 10 pts shared across Factors 1–4"`.
- **Verification**: `37/37` unit tests passed.

---

## [v3.0.1] — 2026-12-17 — Data Leakage Audit & Stratified Dev/Holdout Split
- **Leakage Audit**: Confirmed zero runtime leakage (`app.py` and `src/` never load gold sets or hardcode student IDs), and identified evaluation/tuning leakage from 100% overlap between `data/students_data.csv` and `data/gold_tuning.csv`.
- **Created Disjoint Stratified Splits**:
  - `data/gold_dev.csv` (30 rows): includes all 10 unit-test-referenced student IDs + 20 stratified rows; forbidden columns (`Engine pick`, `Rating`) stripped.
  - `data/gold_holdout.csv` (20 rows): 0% overlap with `gold_dev.csv` and unit tests, balanced across all 6 active job functions; forbidden columns stripped.
  - `data/gold_tuning.csv` preserved untouched as an archive.
- **Enhanced `scripts/evaluate_gold_set.py`**:
  - Added `--split dev|holdout|both|full` (default: `dev`), automatic `verify_disjoint_splits()` overlap guard, holdout per-row diagnostic suppression (`--reveal-holdout-details` for formal audits), and separate **gate-feasible vs. all-rows** match-rate reporting.
  - Fixed stale `"technical"` career-track check in `check_row_safety()` and `_resolve_family_from_catalog()`.
- **Baseline Snapshot**: Dev gate-feasible `86.2% (25/29)` vs. Holdout `82.4% (14/17)` (`+3.9 pp` gap), `0` ineligible, `0` near-duplicates.
- **Documentation**: Added full logic tracker, live dataset review, prioritized improvements, and leakage audit protocol in `RECOMMENDATION_LOGIC.md`.

---

## [v3.0.0] — 2026-12-14 — Expanded 58-Program Catalogue & Revised Taxonomy
- **Catalogue Migration (`data/programs.csv`)**:
  - Expanded from 36 to 58 programs across 20 standardized `program_family_id`s and 16 standardized institutes.
  - Switched default file path in `config.py` to `data/programs.csv` (with `Programs.csv` fallback).
  - Made `max_seniority_level` optional in `src/data_validator.py` and `src/recommender.py` (removed from `programs.csv`).
- **Canonical Taxonomy & Normalization (`src/data_loader.py`, `src/data_validator.py`)**:
  - **4 Career Tracks**: `management`, `technology`, `leadership`, `technology_leadership` (auto-normalizing legacy labels like `technical`, `business_strategy`, `domain_specialist`, `technical_leadership`).
  - **9 Target Functions**: `ai`, `general_mgmt`, `hr`, `project_mgmt`, `strategy`, `technology`, `finance`, `operations`, `innovation`.
  - Added numeric extraction for strings like `"5+"` or `"8+ years"` in `minimum_experience_years`.
  - Changed within-family variance in `level_rank`/`target_function`/`career_track` from hard errors to non-blocking data-quality warnings.
- **Versioned Configs Bumped to `v3.0.0`**:
  - Updated `config/function_fit.yaml` (7×9 matrix), `config/track_transition.yaml` (4×4 matrix), and `config/weights.yaml` (`track_caps` + `step_large_jump: 0.55`).
- **Recommender, Tests & Docs**:
  - Updated `src/recommender.py` (Gate 1/2/3, Factor 1/3/4, template reasons, `FAM_EPGAIL`/`FAM_FBM`/`FAM_TLI` labels), `tests/test_logic_checks.py`, `tests/test_recommender.py`, `scripts/evaluate_gold_set.py`, and `HOW_IT_WORKS.txt`.
  - Added `GIT_PUSH_COMMANDS.txt` for pushing all project and CSV files to GitHub.
- **Verification**: `37/37` unit tests passed, `6/6` independent logic checks passed, `0` catalogue validation errors.

---

## [v2.0.0] — 2026-12-05 — Deterministic 5-Gate, 5-Factor Engine & YAML Configs
- Replaced heuristic scoring with a deterministic, config-driven 5-gate eligibility + 5-factor scoring engine (`src/recommender.py`, `src/config_loader.py`).
- Added versioned YAML configs: `config/weights.yaml`, `config/designation_map.yaml`, `config/function_fit.yaml`, `config/track_transition.yaml`.
- Added strict catalogue validation (`src/data_validator.py`), PII-free JSONL audit logging (`src/recommendation_logger.py`), 6 independent logic checks (`tests/test_logic_checks.py`), and gold-set evaluation (`scripts/evaluate_gold_set.py`).
- Updated `HOW_IT_WORKS.txt` and `src/ai_explainer.py` (strict template-rephrasing mode).

---

## [v1.1.0] — 2026-11-30 — Groq Explainer & Functional Guide
- Enhanced recommendation engine (`src/recommender.py`), UI cards (`src/ui_components.py`), and Groq AI explanation generator (`src/ai_explainer.py`).
- Added initial non-technical guide (`HOW_IT_WORKS.txt`).

---

## [v1.0.0] — 2026-11-15 — Initial Release
- Initial commit of the Student Course Recommendation System (`app.py`, `config.py`, `src/`, `assets/styles.css`, `data/programs.csv`, `data/students_data.csv`, and unit/E2E test suites).
