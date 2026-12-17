# ProgramMatch AI — Recommendation Logic Tracker & Review

> **Last Updated:** 2026-12-17  
> **Active Config Versions:** `weights: 4.2.0` | `function_fit: 3.0.0` | `track_transition: 4.0.0` | `designation_map: 3.2.0`  
> **Active Datasets:** `data/programs.csv` (58 programs, 20 families) · `data/students_data.csv` (50 students) · `data/unseen_student_data.csv` (10 unseen test students) · `data/new_unseen.csv` (10 unseen test students) · `data/gold_dev.csv` (30 dev) · `data/gold_holdout.csv` (20 holdout)

---

## 1. Current Recommendation Pipeline (v3.0.0)

All filtering, scoring, and ranking is 100% deterministic Python driven by versioned YAML files in `config/`. The optional Groq LLM (`src/ai_explainer.py`) only rephrases template reasons and never changes scores or rankings.

### Step 1: Data Loading & Normalization (`src/data_loader.py`, `src/data_validator.py`)
- **Eligible Student Queue**: `enrollment_status == "completed"` OR (`enrollment_status == "in_progress"` AND `completion_percentage >= 80%`). Withdrawn students and `< 80%` in-progress students are excluded.
- **Canonical Career Tracks (4)**:
  - `management` (maps `Management`, `business_strategy`, `domain_specialist`)
  - `technology` (maps `technical`)
  - `leadership`
  - `technology_leadership` (maps `technical_leadership`, `technology and leadership`)
- **Canonical Target Functions (9)**:
  - `ai`, `general_mgmt`, `hr`, `project_mgmt`, `strategy`, `technology`, `finance`, `operations`, `innovation`
- **Optional Fields**: `max_seniority_level` is optional (removed from `data/programs.csv`); if present in custom data, it is still validated and enforced.

### Step 2: Derived Student Profile (`src/recommender.py`)
1. **Student Function** (`config/designation_map.yaml`): Derived from `designation` into 1 of 7 buckets (`technology`, `hr`, `finance`, `operations`, `project_mgmt`, `general_mgmt`, `unknown`).
2. **Seniority Level (1–5)**:
   - `1`: Engineer / Analyst / Graduate
   - `2`: Senior / Lead / Architect
   - `3`: Manager / Senior Manager
   - `4`: Head / Director / VP / General Manager
   - `5`: CXO / CEO / CTO / CFO / COO / CHRO / MD / Founder
   - **Experience caps**: `< 4 yrs` → max level 2; `< 8 yrs` → max level 3.
   - **Experience floor**: `>= 8 yrs` with level 1–2 title → bumped to level 3 (`medium` confidence).
3. **Qualification Ordinal (1–4)**: `1` Diploma, `2` Graduate, `3` Postgraduate, `4` Doctorate.
4. **Completed Background**: `highest_completed_level`, `enrolled_program_codes`, `enrolled_family_ids`, `known_domains`, `known_tracks`, `known_skill_tokens` (dropping `Tools:` clauses and standalone tool names).

### Step 3: 8 Hard Eligibility Gates
A candidate program is blocked before scoring if it fails any gate:
1. **Gate 1 — No Repeats**: Blocks exact `current_program_code`, any program sharing `program_family_id`, cross-family `AI_L2_CLUSTER` (`FAM_EPLAI`, `FAM_EPGAIL`, `FAM_EPGAAI`) `level_rank <= 2` repeats regardless of `career_track` (while allowing upward `level_rank >= 3` progression), and same-level/lower repeats in the same `domain` for `technology` / `technology_leadership` tracks.
2. **Gate 2 — No Level Regression (`same_function_downgrade` / `level_regression`)**: Blocks `level_rank < highest_completed_level` whenever the candidate shares `Target_Function` or `domain` with the student's function or completed history; universally blocks `level_rank <= 2` when `highest_completed_level >= 3`; and blocks cross-function regressions exceeding `downgrade_tolerance` (`1`).
3. **Gate 3 — Seniority Check**: Requires `student_seniority >= min_seniority_level` (and `<= max_seniority_level` if present).
4. **Gate 4 — Experience Check**: Requires `experience_years >= minimum_experience_years`. Also enforces an executive floor: students with `< 5` years experience are blocked from executive programs (`level_rank >= 3` or `min_seniority_level >= 3`).
5. **Gate 5 — Qualification Check**: Requires `student_qualification_ordinal >= program_qualification_ordinal` (skipped with warning if blank).
6. **Gate 6 — Redundant MBA/PGDM (`redundant_mba_pgdm`)**: Blocks `FAM_PGDM` when the student already holds an `MBA` or `PGDM` in `qualification` or `degree_name`, OR has completed a senior executive GM program in `{"FAM_SMP", "FAM_GSLP", "FAM_GSMP"}` at `level >= 4`, OR holds a PhD (`qualification_ordinal == 4`) with `highest_completed_level >= 4`.
7. **Gate 7 — Niche Audience Check (`niche_audience_mismatch`)**: Config-driven `niche_family_gates` restricts `FAM_FBM` (Family Business Management) to designations/goals matching founder/promoter/owner/entrepreneur/MD/family business keywords.
8. **Gate 8 — Unrelated Specialist Track (`unrelated_specialist_mismatch`)**: When `student_function != "unknown"` and `target_function` is a specialist track in `{"hr", "finance", "operations", "project_mgmt"}`, blocks the program if `function_fit <= 0.15` (keeping `general_mgmt`, `strategy`, `innovation`, `ai`, and `technology` exempt for cross-functional broadening).

### Step 4: 5-Factor Scoring (0–100 Points)
When `goal_text` is blank **and** `industry_status == "neutral"`, the 10 pts of Factor 5 are redistributed proportionally across Factors 1–4 (`33.33 / 27.78 / 22.22 / 16.67`). When `industry_status` is explicitly `"matched"` (`1.0`) or `"mismatch"` (`0.2`), Factor 5 stays active with `10.0 pts`.

| # | Factor | Base Weight | Logic Summary |
|---|---|---:|---|
| 1 | **Function Fit** | 30 | Matrix lookup (`config/function_fit.yaml`) for `student_function × target_function`. Executive tech/AI leadership (`level_rank >= 4`, `leadership`) applies non-tech overrides (`0.1` for HR/Fin/Ops/PM, `0.35` for General Mgmt). |
| 2 | **Complement & Novelty** | 25 | Decoupled blend (`config/track_transition.yaml` v4.0.0): `0.55 × track_transition + 0.45 × (1 - token_overlap_ratio)`. Same track AND same domain sets `track_transition = 0.0` without zeroing out genuine new skills. |
| 3 | **Seniority & Experience** | 20 | `1.0` baseline; `-0.08` penalty when `student_sen - min_sen >= 2` (for `level_rank < 5`); over-experience penalty (`0.025/yr` past `min_exp + 10 yrs`, capped at `0.25`). |
| 4 | **Level Step** | 15 | `+1` level → `1.0`, `+2` → `0.75`, `+3+` → `0.55`, `0` or cross-fn complement → `0.5`, `-1` → `0.0`, `<= -2` → `0.0`. |
| 5 | **Goal & Industry** | 10 | With `goal_text`: `85%` goal keyword recall + `15%` industry match. Without `goal_text`: uses `industry_score` (`1.0` matched / `0.2` mismatch) when non-neutral; redistributed only when neutral. |

### Step 5: Post-Scoring Re-Ranking
1. **Family Collapse**: Keep the highest-scoring program per `program_family_id`; attach other institutes as `institute_alternatives`.
2. **Minimum Score Cutoff**: Drop anything `< 40.0` (returns `"No strong match"` if 0 pass).
3. **Strict Descending Score Sort**: Ranks strictly by final post-redistribution Match Score descending (`tie_margin = 0.0`), breaking exact score ties deterministically by smaller `level_rank_gap`, then `program_code` ascending.
4. **Track Diversity Cap**: At most `1` `technology` program and at most `2` of any other `career_track` in Top 3.

---

## 2. Live Dataset Review & Benchmark Snapshot

- **Unit Tests**: `37/37` passing (`unittest discover -s tests`)
- **Independent Logic Checks**: `6/6` passing
- **Gold-Set Evaluation (`gold_tuning.csv`)**:
  - In-catalogue rows scored: `50/50` (0 out-of-catalogue)
  - Rows with ≥1 expert family match (or no-match): `39/50 (78.0%)`
  - Expert picks in Top 3: `43/102 (42.2%)`
  - Ineligible programs shown: `0/50 (0.0%)`
  - Near-duplicate families shown: `0/50 (0.0%)`
  - Rows returning `"No strong match"`: `4/50`
- **Top Recommended Families across 50 Students**:
  - `FAM_CEO` (22× in Top 3, 12× at #1), `FAM_GSLP` (20× in Top 3), `FAM_EPSL` (11×), `FAM_PGDM` (10×), `FAM_TLI` (8×), `FAM_SMP` (8×), `FAM_EPGAIL` (8×), `FAM_EPGAAI` (7×), `FAM_CTO` (7×), `FAM_EPSLIAI` (6×), `FAM_EPLAI` (6×), `FAM_FBM` (5×).

---

## 3. Recommended Improvements (Prioritized)

### P0 — High Impact (Data & Family Taxonomy)

1. **Deduplicate / Group AI-for-Leaders Families (`FAM_EPLAI`, `FAM_EPGAIL`, `FAM_EPGAAI`)**
   - **Observation**: Splitting level-2 AI-for-Leaders across 3 families causes two issues:
     - A single student can get two near-identical AI-for-Leaders programs in Top 3 (e.g., `STU029` gets both `FAM_EPGAIL` and `FAM_EPLAI` because `FAM_EPLAI` has mixed `career_track` values).
     - Experts treat them as interchangeable (`STU036` got `FAM_EPGAAI` vs expert `FAM_EPLAI`; `STU050` got `FAM_EPLAI` vs expert `FAM_EPGAIL`).
   - **Recommendation**: Either unify all level-2 AI-for-Leaders programs under one `program_family_id` (or add a `max_same_target_function_ai_in_top_3: 1` diversity cap in `weights.yaml` so at most 1 level-2 AI program appears in Top 3).

2. **Separate Distinct Programs Currently Merged into the Same Family**
   - **Observation**:
     - `IITH-EPDTI` (Design Thinking & Innovation, `Innovation`) is currently inside `FAM_EPSL` (Strategy & Leadership). This causes Gate 1 to block `EPSL` for students who completed `IITH-EPDTI`.
     - `IIMV-EPPMT` / `IITH-SPM` (Level 2 Project Management) are in the same `FAM_SPM` family as `IIML-EPSPML` / `IITK E&ICT PCSPM` (Level 3 Strategic Project Management & Leadership). This blocks `STU031` (PMO Head who completed `IIMV-EPPMT`) from progressing to Level-3 `IIML-EPSPML`.
   - **Recommendation**: Move `IITH-EPDTI` to `FAM_DESIGN_THINKING` and Level-3 Strategic PM programs (`IIML-EPSPML`, `IITK E&ICT PCSPM`) to `FAM_SPML`.

3. **Standardize `career_track` Within Each Family & `domain` Across the Catalogue**
   - **Observation**:
     - 13 data-quality warnings fire because sibling programs in the same family have different `career_track` values (e.g., `FAM_CFO` and `FAM_COO` mix `leadership` and `management`; `FAM_EPLAI` mixes `leadership`, `technology`, and `technology_leadership`).
     - `domain` currently has 26 inconsistent free-text strings (e.g., `AI`, `AI for Leaders`, `Leadership with AI`, `Artificial Intelligence / Generative AI`), which weakens exact-match repeat detection in Gate 1 and Factor 2.
   - **Recommendation**: Align `career_track` within each family and standardize `domain` to ~10 canonical values (`AI`, `Technology`, `General_Management`, `Strategy`, `HR`, `Finance`, `Operations`, `Project_Management`, `Innovation`, `Family_Business`).

### P1 — Medium Impact (Scoring & Ranking Logic)

4. **Prevent Niche Programs (`FAM_FBM`) from Showing to Non-Target Corporate Executives**
   - **Observation**: `IIMV Family Business Management` (`FAM_FBM`) appears in Top 3 for 5 corporate leaders (e.g., `Group CHRO`, `Director - Innovation`) who are not family-business promoters, founders, or entrepreneurs.
   - **Recommendation**: Add a lightweight `target_roles` / niche-audience check in scoring (or a `niche_audience_keywords` rule in config) so Family Business Management only scores highly when the student's `designation`, `industry`, or `goal_text` signals Founder / Promoter / Entrepreneur / Family Business.

5. **Reduce `FAM_CEO` / `FAM_GSLP` Over-Dominance for Mid-Senior Specialists**
   - **Observation**: `FAM_CEO` (22/46) and `FAM_GSLP` (20/46) appear in Top 3 for nearly half of all students, often outscoring closer functional/AI next steps for Level-4/5 HR, Finance, and Ops leaders (`STU030`, `STU036`, `STU050`).
   - **Recommendation**:
     - Slightly lower `general_mgmt` function fit for specialist functions from `0.80` → `0.72` (keeping `strategy` at `0.75` and `ai` at `0.65`–`0.70`), OR
     - Cap `general_mgmt` executive leadership (`FAM_CEO` + `FAM_GSLP`) to at most 1 in Top 3 so every executive sees a balanced mix of **1 Executive Leadership + 1 AI/Tech + 1 Functional/Strategy** option.

6. **Incorporate `target_roles` Signal into Scoring**
   - **Observation**: `target_roles` is populated for all 58 programs in `data/programs.csv` but is currently only used when `goal_text` is non-empty.
   - **Recommendation**: Add a small `designation ↔ target_roles` overlap bonus (e.g., 5–10% inside Factor 1 or Factor 3) so role-specific programs (`CFO`, `CHRO`, `COO`, `CTO`, `FBM`, `TLI`) rank naturally higher for matching titles without hard-blocking career switchers.

### P2 — Nice-to-Have (Robustness & Monitoring)

7. **Add Automated Distribution & Regression Checks to `scripts/evaluate_gold_set.py`**
   - Track Top-3 family concentration (flag if any single family appears in >40% of recommendations) and within-family attribute drift count on every catalogue update.

---

## 4. Data Leakage Audit & Anti-Leakage Evaluation Protocol

### Audit Findings (2026-12-17)
- **Runtime / Production Code (`app.py`, `src/`, `config/`)**: **No leakage.** The live application never loads `gold_tuning.csv`, `gold_dev.csv`, or `gold_holdout.csv`, and contains zero student-ID-specific overrides.
- **Evaluation / Tuning Process**: **Evaluation leakage was identified** — previously, all 50 students (`STU001`–`STU050`) in `data/gold_tuning.csv` were the exact same 50 students in `data/students_data.csv`, with no held-out split. Additionally, 4 rows had expert picks where *all* expert families violated hard eligibility gates (causing raw metrics to penalize correct gate enforcement).

### Implemented Controls (`scripts/evaluate_gold_set.py`)
1. **Stratified 60/40 Split (`seed=42`)**:
   - `data/gold_dev.csv` (**30 rows**): Used for day-to-day tuning and root-cause diagnosis. Contains all 10 unit-test-referenced student IDs (`STU001`, `STU003`, `STU014`, `STU024`, `STU025`, `STU033`, `STU041`, `STU045`, `STU047`, `STU048`) plus 20 stratified rows across all job functions.
   - `data/gold_holdout.csv` (**20 rows**): Strictly disjoint from `gold_dev.csv` (0 overlapping IDs, 0 unit-test-pinned IDs), balanced across all 6 active job functions (`finance: 2, general_mgmt: 5, hr: 4, operations: 2, project_mgmt: 2, technology: 5`).
   - All forbidden leakage columns (`Engine pick`, `Rating`, etc.) were stripped when generating both split files. `data/gold_tuning.csv` is retained untouched as an archive.
2. **Automatic Disjointness Verification**: `verify_disjoint_splits()` fails loudly with `ValueError` if any student ID ever overlaps between `gold_dev.csv` and `gold_holdout.csv`.
3. **Holdout Detail Suppression**: Per-student failed-row diagnostics are hidden by default on `--split holdout` and `--split both` to prevent visual overfitting to holdout rows (pass `--reveal-holdout-details` only for formal audits).
4. **Gate-Feasible vs. Raw Metrics**: Both all-rows and gate-feasible match rates are reported separately so rows with gate-violating expert labels are visible for counsellor review without pressuring anyone to weaken hard eligibility gates.

### Evaluation Commands
```bash
# Default: tune & inspect diagnostics on dev split only (30 rows)
./venv/bin/python scripts/evaluate_gold_set.py

# Check generalization gap on dev vs holdout (holdout per-row details suppressed)
./venv/bin/python scripts/evaluate_gold_set.py --split both

# Evaluate holdout summary only (20 rows)
./venv/bin/python scripts/evaluate_gold_set.py --split holdout
```

### Baseline Dev vs. Holdout Snapshot (v3.0.0)
| Split | Rows | All-Rows Match | Gate-Feasible Match | Gate-Blocked Labels | Ineligible / Near-Dup |
|---|---:|---:|---:|---:|---:|
| **Dev** (`gold_dev.csv`) | 30 | `25/30 (83.3%)` | `25/29 (86.2%)` | 1 | `0 / 0` |
| **Holdout** (`gold_holdout.csv`) | 20 | `14/20 (70.0%)` | `14/17 (82.4%)` | 3 | `0 / 0` |
| **Generalization Gap** | — | `+13.3 pp` | **`+3.9 pp`** | — | `0 / 0` |

> **Important Historical Caveat:** Because `v2.0.0`–`v3.0.0` configs were originally developed while inspecting the full 50-row `gold_tuning.csv`, splitting the existing 50 rows prevents **all future** tuning leakage going forward. For a 100% historically unseen holdout, replace or append `data/gold_holdout.csv` with 30–50 newly enrolled real students not present in `data/students_data.csv`.

---

## 5. Logic Change Log

| Date | Version | Summary of Changes | Dev / Holdout Match (Gate-Feasible) | Logic Checks | Unit Tests |
|---|---|---|---:|---:|---:|
| 2026-12-05 | `v2.0.0` | Initial deterministic 5-gate, 5-factor engine with YAML configs (`Programs.csv`, 36 programs) | ~82% (full 50) | 6/6 | 37/37 |
| 2026-12-14 | `v3.0.0` | Migrated to `data/programs.csv` (58 programs, 20 families); 4 canonical `career_track`s; 9 `target_function`s; removed required `max_seniority_level`; tuned `step_large_jump` to `0.55` | `39/50 (78.0%)` (full 50) | 6/6 | 37/37 |
| 2026-12-17 | `v3.0.1` (Eval Split) | Split `gold_tuning.csv` into disjoint `gold_dev.csv` (30) & `gold_holdout.csv` (20) with forbidden columns stripped; added `--split dev\|holdout\|both\|full`, overlap guard, holdout detail suppression, gate-feasible metric, and fixed stale `"technical"` safety check | Dev `86.2%` / Holdout `82.4%` (`+3.9 pp`) | 6/6 | 37/37 |
| 2026-12-17 | `v3.0.2` (UI Breakdown) | Redesigned 5-factor weighted score breakdown cards (`src/ui_components.py`, `assets/styles.css`) with weight pills, weighted points earned, 1-line factual signals, equal-height alignment, and non-empty 5th Goal & Industry card | Dev `86.2%` / Holdout `82.4%` (`+3.9 pp`) | 6/6 | 37/37 |
| 2026-12-17 | `v4.0.0` (Unseen Audit) | Strict descending score sort (`tie_margin: 0.0`); decoupled `0.55/0.45` track+novelty blend; conditional industry redistribution (only when neutral); cross-fn `level_regression` gate + `-1` step `0.15`; `redundant_mba_pgdm` gate; `FAM_FBM` `niche_audience_mismatch` gate; `R&D` / `Data Governance` / `Product Manager` → `technology` (`designation_map: 3.0.0`) | Dev `92.9%` / Holdout `93.3%` (`-0.5 pp`) | 6/6 | 38/38 |
| 2026-12-17 | `v4.1.0` (Edge-Case Fixes) | Cleaned `IIMR CTO&AI` catalogue row (`Target_Function: Technology`, `min_exp: 10`); added Gate 1 `AI_L2_CLUSTER` L2 cross-family guard; tightened Gate 2 (block `< highest_completed_level` for same function/history, universal L2 block for L3+, `step_minus_one: 0.0`); lowered seniority floor to `>= 8 yrs` (`medium` confidence); made `R&D` mapping industry-aware (`weights: 4.1.0`, `designation_map: 3.1.0`) | Dev `96.3%` / Holdout `93.3%` (`+3.0 pp`) | 6/6 | 43/43 |
| 2026-12-17 | `v4.2.0` (Final Polish) | Added commercial/marketing/sales/growth keywords under `general_mgmt` (`designation_map: 3.2.0`); added Gate 8 `unrelated_specialist_mismatch` (blocks unrelated HR/Finance/Ops/PM when `function_fit <= 0.15`); extended Gate 6 `redundant_mba_pgdm` to block `FAM_PGDM` after L4+ `SMP`/`GSLP`/`GSMP` or PhD (`weights: 4.2.0`) | Dev `96.3%` / Holdout `93.3%` (`+3.0 pp`, Holdout picks `45.2%`) | 6/6 | 46/46 |
