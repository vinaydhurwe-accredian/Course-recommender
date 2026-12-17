# Unseen Student Recommendations (Engine Output Only)

> **Generated:** 2026-12-17 14:45  
> **Datasets:** `data/unseen_student_data.csv` (10 students: 9 matched, 1 no-match) & `data/new_unseen.csv` (10 students: 10 matched, 0 no-match) — **20 unseen students evaluated (19 with >=1 match, 1 with 0 matches)**  
> **Catalogue:** `data/programs.csv` (58 programs, 20 families)  
> **Config Versions:** `{'weights': '4.2.0', 'designation_map': '3.2.0', 'track_transition': '4.0.0', 'function_fit': '3.0.0'}`  
> **LLM Used:** No (100% deterministic engine output)

---

## Weights, Eligibility Gates & Scoring Logic Used (`v4.2.0`)

### 1. Derived Student Profile (`config/designation_map.yaml` v3.2.0)
- **Job Function (7 buckets, evaluated in strict domain-first priority)**:
  `hr` → `finance` → `operations` → `project_mgmt` → **conditional `R&D` rule** → `technology` (includes `AI`, `Data`, `Data Governance`, `Product Manager`, `Engineering`, `IT`) → `general_mgmt` (includes `CEO`, `MD`, `GM`, `VP`, `Strategy`, plus commercial/marketing keywords `marketing`, `sales`, `brand`, `growth`, `commercial`, `business development`, `gtm`, `go-to-market`, `revenue`) → `unknown`.
  - **Industry-Aware `R&D` Mapping**: `R&D` maps to `technology` only when the designation also contains a tech/AI/software keyword (`AI`, `ML`, `Data`, `Software`, `IT`, `Digital`, `Cloud`, `Tech`, etc.) OR `current_industry` is in `{"IT", "Telecommunications", "E-commerce"}`; otherwise `R&D` maps to `general_mgmt` (preventing Healthcare/Pharma/Manufacturing R&D leaders from being routed into IT CTO programs).
  - Domain keywords always take priority over generic rank titles (`GM`, `VP`, `Director`, `Head`).
- **Seniority Level (1–5)**:
  - `1` Engineer/Analyst/Graduate · `2` Senior/Lead/Architect · `3` Manager/Principal/Consultant · `4` Head/Director/VP/GM · `5` CXO/CEO/CTO/CFO/COO/CHRO/MD/Founder.
  - **Experience caps**: `< 4 yrs` capped at Level `2`; `< 8 yrs` capped at Level `3`.
  - **Experience floor**: `>= 8 yrs` with Level `1–2` title promoted to Level `3` (`medium` confidence), eliminating the 8–9 year dead zone for senior individual contributors.
- **Qualification Ordinal (1–4)**: `1` Diploma · `2` Graduate · `3` Postgraduate (`MBA`, `PGDM`, `M.Tech`, `M.Sc`, `MCA`, `CA`) · `4` Doctorate (`PhD`).

### 2. Hard Eligibility Gates (8 Gates — Applied Before Scoring)
A program is excluded before scoring if it triggers any gate:
1. **No Repeats (`completed_or_enrolled_program` / `same_program_family` / `same_content_repeat`)**: Excludes the student's current/completed program, any sibling in the same `program_family_id`, cross-family `level_rank <= 2` repeats within `AI_L2_CLUSTER = {"FAM_EPLAI", "FAM_EPGAIL", "FAM_EPGAAI"}` regardless of `career_track` (while allowing upward `level_rank >= 3` progression such as `IIM-Ranchi-EPGAAI`), and same-level/lower repeats in the same `domain` for `technology` / `technology_leadership`.
2. **No Level Regression (`same_function_downgrade` / `level_regression`)**:
   - Blocks `level_rank < highest_completed_level` whenever the candidate shares `Target_Function` or `domain` with the student's function or completed history.
   - Universally blocks `level_rank <= 2` when `highest_completed_level >= 3` (preventing L3/L4/L5 professionals from dropping into L2 courses).
   - Blocks cross-function regressions where `level_rank < highest_completed_level - 1`.
3. **Seniority Minimum (`seniority_below_min`)**: Requires `student_seniority >= min_seniority_level` (and `<= max_seniority_level` if specified).
4. **Experience Minimum & Executive Floor (`below_minimum_experience` / `experience_floor_executive`)**: Requires `experience_years >= minimum_experience_years`; students with `< 5 yrs` experience are blocked from executive programs (`level_rank >= 3` or `min_seniority_level >= 3`).
5. **Qualification Minimum (`below_qualification_min`)**: Requires `student_qualification_ordinal >= program_qualification_ordinal`.
6. **Redundant MBA/PGDM (`redundant_mba_pgdm`)**: Blocks `FAM_PGDM` when the student's `qualification`/`degree_name` already contains `MBA` or `PGDM`, OR when `highest_completed_level >= 4` after completing `{"FAM_SMP", "FAM_GSLP", "FAM_GSMP"}`, OR when `student_qualification_ordinal == 4` (PhD) with `highest_completed_level >= 4`.
7. **Niche Audience Fit (`niche_audience_mismatch`)**: Restricts `FAM_FBM` (Family Business Management) to designations/goals matching `founder`, `co-founder`, `promoter`, `owner`, `proprietor`, `entrepreneur`, `managing director`, `family business`, or `family office`.
8. **Unrelated Specialist Track (`unrelated_specialist_mismatch`)**: When `student_function != "unknown"` and `Target_Function` is in `{"hr", "finance", "operations", "project_mgmt"}`, blocks the program if `function_fit <= 0.15` (keeping `general_mgmt`, `strategy`, `innovation`, `ai`, and `technology` exempt for cross-functional broadening).

### 3. Weighted Scoring Model (100 Points Total)

| # | Factor | Base Weight (5 Signals) | Redistributed Weight (4 Signals*) | How It Is Calculated |
|---|---|---:|---:|---|
| 1 | **Function Fit** | **30.0 pts** | **33.33 pts** | Lookup in `config/function_fit.yaml` (`student_function × program_target_function`: `1.0` exact match, `0.8–0.95` general mgmt/strategy, `0.6` AI for non-tech leaders, `0.1` unrelated specialist; executive tech/AI leadership `level >= 4` overrides non-tech specialists to `0.1` and general mgmt to `0.35`). |
| 2 | **Complement & Novelty** | **25.0 pts** | **27.78 pts** | Decoupled blend (`config/track_transition.yaml` v4.0.0): `0.55 × track_transition + 0.45 × skill_novelty`, where `skill_novelty = 1 - token_overlap_ratio` (ignoring `Tools:` lists). Same track + same domain sets `track_transition = 0.0` while preserving genuine new-skill credit. |
| 3 | **Seniority & Experience** | **20.0 pts** | **22.22 pts** | Starts at `1.0`; `-0.08` gap penalty if `student_seniority - min_seniority >= 2` (for `level < 5`); `-0.025/yr` over-experience penalty beyond `min_exp + 10 yrs` (max `-0.25`, floor `0.30`). |
| 4 | **Level Step** | **15.0 pts** | **16.67 pts** | Relative to `highest_completed_level`: `+1` → `1.0` · `+2` → `0.75` · `+3+` → `0.55` · `0` (same level) or cross-function complement → `0.50` · `-1` (1 level down) → `0.0` · `<= -2` → `0.0`. |
| 5 | **Goal & Industry** | **10.0 pts** | **0.0 pts*** | • **With `goal_text`**: `0.85 × goal_keyword_recall + 0.15 × industry_score` (`10.0 pts` active).<br>• **No `goal_text`, explicit industry (`matched` = `1.0`, `mismatch` = `0.2`)**: `industry_score` is scored directly (`10.0 pts` active).<br>• ***No `goal_text` AND `neutral` industry**: `10.0 pts` are redistributed proportionally across Factors 1–4 (`33.33 / 27.78 / 22.22 / 16.67`). |

### 4. Post-Scoring Re-Ranking Rules
1. **Family Collapse**: Collapses multiple institutes offering the same `program_family_id` into one entry (keeping the highest-scoring program as primary and listing sibling institutes as alternatives).
2. **Minimum Score Cutoff**: Drops any family scoring `< 40.0 / 100` (returns `No strong match` if none pass).
3. **Strict Score Ordering**: Ranks strictly by final post-redistribution Match Score descending (`tie_margin = 0.0`; exact ties broken by `level_rank_gap` ascending, then `program_code` alphabetically).
4. **Track Diversity Cap**: At most `1` `technology` program and at most `2` of any other `career_track` (`leadership`, `management`, `technology_leadership`) in Top 3.

---

# Part 1 — Unseen Cohort 1 (`data/unseen_student_data.csv`, `STU051–STU060`)

## STU051 — Director - Supply Chain Analytics
- **Profile:** Current Program: `IIMV-EPLAI` (completed, 100%) | Experience: 14 yrs | Qualification: MBA (MBA - Operations) | Industry: Logistics
- **Derived Engine Profile:** Function: `operations` | Seniority: `4` (title=4, cap=None, conf=high) | Highest Completed Level: `2`
- **Eligible Programs Evaluated:** 24 | **Gate-Blocked:** 34

| Rank | Program Family | Primary Program (code) | Institute (+ Alternatives) | Track / Target Fn / Level | Match Score |
|---:|---|---|---|---|---:|
| 1 | **COO** (`FAM_COO`) | IIM Kashipur \| The COO Program (`IIM-Kashipur-COO`) | IIM Kashipur (+ IIM Ranchi) | `leadership` / `operations` / Lvl 5 | **91.2 / 100** |
| 2 | **Strategy, Leadership & Innovation in AI** (`FAM_EPSLIAI`) | IIM V EPSLIAI (`EPSLIAI`) | IIM Visakhapatnam (+ IIM Sirmaur, IIM Visakhapatnam) | `management` / `strategy` / Lvl 3 | **89.1 / 100** |
| 3 | **Strategy & Leadership (S&L)** (`FAM_EPSL`) | XLRI S&L (`EPSL`) | XLRI (+ IIM Ranchi, IIT Hyderabad) | `management` / `strategy` / Lvl 3 | **88.9 / 100** |

### #1 COO — `IIM-Kashipur-COO` (91.2 / 100)
- **Weighted Breakdown:** Function Fit: `30.0/30.0` (100%) · Complement & Novelty: `23.0/25.0` (92%) · Seniority & Exp: `20.0/20.0` (100%) · Level Step: `8.2/15.0` (55%) · Goal & Industry: `10.0/10.0` (100%, industry=`matched`)
- **Engine Reasons:**
  - Matches student function (operations) with program target function (operations).
  - Moves from technology to leadership.
  - Student seniority is 4; program requires seniority 4+.
  - Student has 14 years experience; program requires 10+ years.
  - 15 of 20 skills are new.
  - Program level is 5 vs completed level 2.

### #2 Strategy, Leadership & Innovation in AI — `EPSLIAI` (89.1 / 100)
- **Weighted Breakdown:** Function Fit: `22.5/30.0` (75%) · Complement & Novelty: `21.6/25.0` (87%) · Seniority & Exp: `20.0/20.0` (100%) · Level Step: `15.0/15.0` (100%) · Goal & Industry: `10.0/10.0` (100%, industry=`matched`)
- **Engine Reasons:**
  - Broadens student function (operations) into strategy.
  - Moves from technology to management.
  - Student seniority is 4; program requires seniority 3+.
  - Student has 14 years experience; program requires 5+ years.
  - 15 of 21 skills are new.
  - Program level is 3 vs completed level 2.

### #3 Strategy & Leadership (S&L) — `EPSL` (88.9 / 100)
- **Weighted Breakdown:** Function Fit: `25.0/33.3` (75%) · Complement & Novelty: `25.0/27.8` (90%) · Seniority & Exp: `22.2/22.2` (100%) · Level Step: `16.7/16.7` (100%) · Goal & Industry: `redistributed` (industry=`neutral`)
- **Engine Reasons:**
  - Broadens student function (operations) into strategy.
  - Moves from technology to management.
  - Student seniority is 4; program requires seniority 3+.
  - Student has 14 years experience; program requires 8+ years.
  - 16 of 18 skills are new.
  - Program level is 3 vs completed level 2.

---
## STU052 — VP - Engineering
- **Profile:** Current Program: `IIM-TRICHY-CTO` (in_progress, 88%) | Experience: 19 yrs | Qualification: B.Tech (B.Tech - Electronics & Communication) | Industry: Telecommunications
- **Derived Engine Profile:** Function: `technology` | Seniority: `4` (title=4, cap=None, conf=high) | Highest Completed Level: `5`
- **Eligible Programs Evaluated:** 11 | **Gate-Blocked:** 47

| Rank | Program Family | Primary Program (code) | Institute (+ Alternatives) | Track / Target Fn / Level | Match Score |
|---:|---|---|---|---|---:|
| 1 | **CEO** (`FAM_CEO`) | PG certificate program in CEO (`IIMR PGCEO`) | IIM Ranchi (+ IIM Visakhapatnam) | `leadership` / `general_mgmt` / Lvl 5 | **81.2 / 100** |
| 2 | **CDAIO** (`FAM_CDAIO`) | IIM Visakhapatnam \| CDAIO (`CDAIO`) | IIM Visakhapatnam (+ IIM Lucknow) | `leadership` / `ai` / Lvl 5 | **76.4 / 100** |
| 3 | **GSMP** (`FAM_GSMP`) | XLRI GSMP \| (`XLRIJ-EDPGSM`) | XLRI | `management` / `general_mgmt` / Lvl 4 | **69.8 / 100** |

### #1 CEO — `IIMR PGCEO` (81.2 / 100)
- **Weighted Breakdown:** Function Fit: `26.7/33.3` (80%) · Complement & Novelty: `24.0/27.8` (86%) · Seniority & Exp: `22.2/22.2` (100%) · Level Step: `8.3/16.7` (50%) · Goal & Industry: `redistributed` (industry=`neutral`)
- **Engine Reasons:**
  - Broadens student function (technology) into general mgmt.
  - Moves from leadership to leadership.
  - Student seniority is 4; program requires seniority 4+.
  - Student has 19 years experience; program requires 8+ years.
  - 26 of 26 skills are new.
  - Program level is 5 vs completed level 5.

### #2 CDAIO — `CDAIO` (76.4 / 100)
- **Weighted Breakdown:** Function Fit: `33.3/33.3` (100%) · Complement & Novelty: `12.5/27.8` (45%) · Seniority & Exp: `22.2/22.2` (100%) · Level Step: `8.3/16.7` (50%) · Goal & Industry: `redistributed` (industry=`neutral`)
- **Engine Reasons:**
  - Complements student function (technology) with ai capabilities.
  - Moves from leadership to leadership.
  - Student seniority is 4; program requires seniority 4+.
  - Student has 19 years experience; program requires 10+ years.
  - 16 of 16 skills are new.
  - Program level is 5 vs completed level 5.

### #3 GSMP — `XLRIJ-EDPGSM` (69.8 / 100)
- **Weighted Breakdown:** Function Fit: `26.7/33.3` (80%) · Complement & Novelty: `20.9/27.8` (75%) · Seniority & Exp: `22.2/22.2` (100%) · Level Step: `0.0/16.7` (0%) · Goal & Industry: `redistributed` (industry=`neutral`)
- **Engine Reasons:**
  - Broadens student function (technology) into general mgmt.
  - Moves from leadership to management.
  - Student seniority is 4; program requires seniority 4+.
  - Student has 19 years experience; program requires 10+ years.
  - 16 of 16 skills are new.
  - Program level is 4 vs completed level 5.

---
## STU053 — Lead Machine Learning Engineer
- **Profile:** Current Program: `ACPAIL` (completed, 100%) | Experience: 9 yrs | Qualification: M.Tech (M.Tech - Data Science) | Industry: E-commerce
- **Derived Engine Profile:** Function: `technology` | Seniority: `3` (title=2, cap=None, conf=medium) | Highest Completed Level: `2`
- **Eligible Programs Evaluated:** 13 | **Gate-Blocked:** 45

| Rank | Program Family | Primary Program (code) | Institute (+ Alternatives) | Track / Target Fn / Level | Match Score |
|---:|---|---|---|---|---:|
| 1 | **Technology Leadership & Innovation** (`FAM_TLI`) | Technology leadership and Innovation (`EPTLI IIT MAdras Pravartak`) | IITM Pravartak | `technology_leadership` / `technology` / Lvl 3 | **95.7 / 100** |
| 2 | **PGDMEx** (`FAM_PGDM`) | PGDM (`GIM`) | Goa Institute of Management (+ IIM Kashipur, IIM Visakhapatnam) | `management` / `general_mgmt` / Lvl 3 | **91.1 / 100** |
| 3 | **Strategy, Leadership & Innovation in AI** (`FAM_EPSLIAI`) | IIM V EPSLIAI (`EPSLIAI`) | IIM Visakhapatnam (+ IIM Sirmaur, IIM Visakhapatnam) | `management` / `strategy` / Lvl 3 | **90.9 / 100** |

### #1 Technology Leadership & Innovation — `EPTLI IIT MAdras Pravartak` (95.7 / 100)
- **Weighted Breakdown:** Function Fit: `33.3/33.3` (100%) · Complement & Novelty: `23.4/27.8` (84%) · Seniority & Exp: `22.2/22.2` (100%) · Level Step: `16.7/16.7` (100%) · Goal & Industry: `redistributed` (industry=`neutral`)
- **Engine Reasons:**
  - Matches student function (technology) with program target function (technology).
  - Moves from technology to technology_leadership.
  - Student seniority is 3; program requires seniority 3+.
  - Student has 9 years experience; program requires 5+ years.
  - 21 of 25 skills are new.
  - Program level is 3 vs completed level 2.

### #2 PGDMEx — `GIM` (91.1 / 100)
- **Weighted Breakdown:** Function Fit: `26.7/33.3` (80%) · Complement & Novelty: `25.6/27.8` (92%) · Seniority & Exp: `22.2/22.2` (100%) · Level Step: `16.7/16.7` (100%) · Goal & Industry: `redistributed` (industry=`neutral`)
- **Engine Reasons:**
  - Broadens student function (technology) into general mgmt.
  - Moves from technology to management.
  - Student seniority is 3; program requires seniority 2+.
  - Student has 9 years experience; program requires 3+ years.
  - 37 of 38 skills are new.
  - Program level is 3 vs completed level 2.

### #3 Strategy, Leadership & Innovation in AI — `EPSLIAI` (90.9 / 100)
- **Weighted Breakdown:** Function Fit: `24.0/30.0` (80%) · Complement & Novelty: `21.9/25.0` (87%) · Seniority & Exp: `20.0/20.0` (100%) · Level Step: `15.0/15.0` (100%) · Goal & Industry: `10.0/10.0` (100%, industry=`matched`)
- **Engine Reasons:**
  - Broadens student function (technology) into strategy.
  - Moves from technology to management.
  - Student seniority is 3; program requires seniority 3+.
  - Student has 9 years experience; program requires 5+ years.
  - 17 of 21 skills are new.
  - Program level is 3 vs completed level 2.

---
## STU054 — Senior Manager - Growth Strategy
- **Profile:** Current Program: `EPGAIL` (completed, 100%) | Experience: 12 yrs | Qualification: PGDM (PGDM - Business Analytics) | Industry: Retail
- **Derived Engine Profile:** Function: `general_mgmt` | Seniority: `3` (title=3, cap=None, conf=high) | Highest Completed Level: `2`
- **Eligible Programs Evaluated:** 11 | **Gate-Blocked:** 47

| Rank | Program Family | Primary Program (code) | Institute (+ Alternatives) | Track / Target Fn / Level | Match Score |
|---:|---|---|---|---|---:|
| 1 | **Strategy & Leadership (S&L)** (`FAM_EPSL`) | XLRI S&L (`EPSL`) | XLRI (+ IIM Ranchi, IIT Hyderabad) | `management` / `strategy` / Lvl 3 | **96.0 / 100** |
| 2 | **Strategy, Leadership & Innovation in AI** (`FAM_EPSLIAI`) | IIM V EPSLIAI (`EPSLIAI`) | IIM Visakhapatnam (+ IIM Sirmaur, IIM Visakhapatnam) | `management` / `strategy` / Lvl 3 | **95.8 / 100** |
| 3 | **Technology Leadership & Innovation** (`FAM_TLI`) | Technology leadership and Innovation (`EPTLI IIT MAdras Pravartak`) | IITM Pravartak | `technology_leadership` / `technology` / Lvl 3 | **66.4 / 100** |

### #1 Strategy & Leadership (S&L) — `EPSL` (96.0 / 100)
- **Weighted Breakdown:** Function Fit: `31.7/33.3` (95%) · Complement & Novelty: `25.4/27.8` (92%) · Seniority & Exp: `22.2/22.2` (100%) · Level Step: `16.7/16.7` (100%) · Goal & Industry: `redistributed` (industry=`neutral`)
- **Engine Reasons:**
  - Broadens student function (general_mgmt) into strategy.
  - Moves from technology to management.
  - Student seniority is 3; program requires seniority 3+.
  - Student has 12 years experience; program requires 8+ years.
  - 17 of 18 skills are new.
  - Program level is 3 vs completed level 2.

### #2 Strategy, Leadership & Innovation in AI — `EPSLIAI` (95.8 / 100)
- **Weighted Breakdown:** Function Fit: `28.5/30.0` (95%) · Complement & Novelty: `22.3/25.0` (89%) · Seniority & Exp: `20.0/20.0` (100%) · Level Step: `15.0/15.0` (100%) · Goal & Industry: `10.0/10.0` (100%, industry=`matched`)
- **Engine Reasons:**
  - Broadens student function (general_mgmt) into strategy.
  - Moves from technology to management.
  - Student seniority is 3; program requires seniority 3+.
  - Student has 12 years experience; program requires 5+ years.
  - 17 of 21 skills are new.
  - Program level is 3 vs completed level 2.

### #3 Technology Leadership & Innovation — `EPTLI IIT MAdras Pravartak` (66.4 / 100)
- **Weighted Breakdown:** Function Fit: `11.7/33.3` (35%) · Complement & Novelty: `24.2/27.8` (87%) · Seniority & Exp: `22.2/22.2` (100%) · Level Step: `8.3/16.7` (50%) · Goal & Industry: `redistributed` (industry=`neutral`)
- **Engine Reasons:**
  - Complements student function (general_mgmt) with technology capabilities.
  - Moves from technology to technology_leadership.
  - Student seniority is 3; program requires seniority 3+.
  - Student has 12 years experience; program requires 5+ years.
  - 23 of 25 skills are new.
  - Program level is 3 vs completed level 2.

---
## STU055 — Head of Digital Transformation
- **Profile:** Current Program: `IITH-EPDTI` (in_progress, 92%) | Experience: 16 yrs | Qualification: B.E. (B.E. - Information Technology) | Industry: BFSI
- **Derived Engine Profile:** Function: `technology` | Seniority: `4` (title=4, cap=None, conf=high) | Highest Completed Level: `2`
- **Eligible Programs Evaluated:** 38 | **Gate-Blocked:** 20

| Rank | Program Family | Primary Program (code) | Institute (+ Alternatives) | Track / Target Fn / Level | Match Score |
|---:|---|---|---|---|---:|
| 1 | **Technology Leadership & Innovation** (`FAM_TLI`) | Technology leadership and Innovation (`EPTLI IIT MAdras Pravartak`) | IITM Pravartak | `technology_leadership` / `technology` / Lvl 3 | **94.5 / 100** |
| 2 | **Generative & Agentic AI for Leaders** (`FAM_EPGAAI`) | IIM Ranchi \| EPGAAI Batch (`IIM-Ranchi-EPGAAI`) | IIM Ranchi (+ SP Jain, IIT Jammu) | `technology` / `ai` / Lvl 3 | **93.9 / 100** |
| 3 | **CTO** (`FAM_CTO`) | IIM-V CTO (`IIMV-CTO`) | IIM Visakhapatnam (+ IIM Ranchi, IIM Tiruchirappalli) | `leadership` / `technology` / Lvl 5 | **90.7 / 100** |

### #1 Technology Leadership & Innovation — `EPTLI IIT MAdras Pravartak` (94.5 / 100)
- **Weighted Breakdown:** Function Fit: `33.3/33.3` (100%) · Complement & Novelty: `22.9/27.8` (82%) · Seniority & Exp: `21.7/22.2` (98%) · Level Step: `16.7/16.7` (100%) · Goal & Industry: `redistributed` (industry=`neutral`)
- **Engine Reasons:**
  - Matches student function (technology) with program target function (technology).
  - Moves from management to technology_leadership.
  - Student seniority is 4; program requires seniority 3+.
  - Student has 16 years experience; program requires 5+ years.
  - 22 of 25 skills are new.
  - Program level is 3 vs completed level 2.

### #2 Generative & Agentic AI for Leaders — `IIM-Ranchi-EPGAAI` (93.9 / 100)
- **Weighted Breakdown:** Function Fit: `33.3/33.3` (100%) · Complement & Novelty: `24.0/27.8` (86%) · Seniority & Exp: `19.9/22.2` (90%) · Level Step: `16.7/16.7` (100%) · Goal & Industry: `redistributed` (industry=`neutral`)
- **Engine Reasons:**
  - Complements student function (technology) with ai capabilities.
  - Moves from management to technology.
  - Student seniority is 4; program requires seniority 2+.
  - Student has 16 years experience; program requires 5+ years.
  - 12 of 14 skills are new.
  - Program level is 3 vs completed level 2.

### #3 CTO — `IIMV-CTO` (90.7 / 100)
- **Weighted Breakdown:** Function Fit: `33.3/33.3` (100%) · Complement & Novelty: `26.0/27.8` (94%) · Seniority & Exp: `22.2/22.2` (100%) · Level Step: `9.2/16.7` (55%) · Goal & Industry: `redistributed` (industry=`neutral`)
- **Engine Reasons:**
  - Matches student function (technology) with program target function (technology).
  - Moves from management to leadership.
  - Student seniority is 4; program requires seniority 4+.
  - Student has 16 years experience; program requires 10+ years.
  - 14 of 16 skills are new.
  - Program level is 5 vs completed level 2.

---
## STU056 — Chief Financial Officer
- **Profile:** Current Program: `IIM-Raipur-GSLP` (completed, 100%) | Experience: 20 yrs | Qualification: CA (Chartered Accountant) | Industry: Pharmaceuticals
- **Derived Engine Profile:** Function: `finance` | Seniority: `5` (title=5, cap=None, conf=high) | Highest Completed Level: `4`
- **Eligible Programs Evaluated:** 19 | **Gate-Blocked:** 39

| Rank | Program Family | Primary Program (code) | Institute (+ Alternatives) | Track / Target Fn / Level | Match Score |
|---:|---|---|---|---|---:|
| 1 | **CFO** (`FAM_CFO`) | PG certificate program in CFO (`IIMR PGCFO`) | IIM Ranchi (+ IIM Visakhapatnam) | `management` / `finance` / Lvl 5 | **90.1 / 100** |
| 2 | **CEO** (`FAM_CEO`) | PG certificate program in CEO (`IIMR PGCEO`) | IIM Ranchi (+ IIM Visakhapatnam) | `leadership` / `general_mgmt` / Lvl 5 | **84.0 / 100** |
| 3 | **SMP** (`FAM_SMP`) | IIM-V SMP (`SMP`) | IIM Visakhapatnam (+ IIM Amritsar, IIM Bodh Gaya) | `management` / `general_mgmt` / Lvl 4 | **75.4 / 100** |

### #1 CFO — `IIMR PGCFO` (90.1 / 100)
- **Weighted Breakdown:** Function Fit: `33.3/33.3` (100%) · Complement & Novelty: `17.9/27.8` (64%) · Seniority & Exp: `22.2/22.2` (100%) · Level Step: `16.7/16.7` (100%) · Goal & Industry: `redistributed` (industry=`neutral`)
- **Engine Reasons:**
  - Matches student function (finance) with program target function (finance).
  - Moves from leadership to management.
  - Student seniority is 5; program requires seniority 4+.
  - Student has 20 years experience; program requires 8+ years.
  - 27 of 39 skills are new.
  - Program level is 5 vs completed level 4.

### #2 CEO — `IIMR PGCEO` (84.0 / 100)
- **Weighted Breakdown:** Function Fit: `26.7/33.3` (80%) · Complement & Novelty: `18.5/27.8` (67%) · Seniority & Exp: `22.2/22.2` (100%) · Level Step: `16.7/16.7` (100%) · Goal & Industry: `redistributed` (industry=`neutral`)
- **Engine Reasons:**
  - Broadens student function (finance) into general mgmt.
  - Moves from leadership to leadership.
  - Student seniority is 5; program requires seniority 4+.
  - Student has 20 years experience; program requires 8+ years.
  - 8 of 26 skills are new.
  - Program level is 5 vs completed level 4.

### #3 SMP — `SMP` (75.4 / 100)
- **Weighted Breakdown:** Function Fit: `24.0/30.0` (80%) · Complement & Novelty: `15.6/25.0` (62%) · Seniority & Exp: `18.4/20.0` (92%) · Level Step: `7.5/15.0` (50%) · Goal & Industry: `10.0/10.0` (100%, industry=`matched`)
- **Engine Reasons:**
  - Broadens student function (finance) into general mgmt.
  - Moves from leadership to management.
  - Student seniority is 5; program requires seniority 3+.
  - Student has 20 years experience; program requires 10+ years.
  - 16 of 21 skills are new.
  - Program level is 4 vs completed level 4.

---
## STU057 — Senior Director - R&D
- **Profile:** Current Program: `IIML-CXO` (completed, 100%) | Experience: 17 yrs | Qualification: PhD (PhD - Biotechnology) | Industry: Healthcare
- **Derived Engine Profile:** Function: `general_mgmt` | Seniority: `4` (title=4, cap=None, conf=high) | Highest Completed Level: `5`
- **Eligible Programs Evaluated:** 7 | **Gate-Blocked:** 51

| Rank | Program Family | Primary Program (code) | Institute (+ Alternatives) | Track / Target Fn / Level | Match Score |
|---:|---|---|---|---|---:|
| 1 | **CEO** (`FAM_CEO`) | PG certificate program in CEO (`IIMR PGCEO`) | IIM Ranchi (+ IIM Visakhapatnam) | `leadership` / `general_mgmt` / Lvl 5 | **83.7 / 100** |
| 2 | **CTO** (`FAM_CTO`) | IIM-V CTO (`IIMV-CTO`) | IIM Visakhapatnam (+ IIM Ranchi, IIM Tiruchirappalli) | `leadership` / `technology` / Lvl 5 | **64.4 / 100** |

### #1 CEO — `IIMR PGCEO` (83.7 / 100)
- **Weighted Breakdown:** Function Fit: `33.3/33.3` (100%) · Complement & Novelty: `19.9/27.8` (72%) · Seniority & Exp: `22.2/22.2` (100%) · Level Step: `8.3/16.7` (50%) · Goal & Industry: `redistributed` (industry=`neutral`)
- **Engine Reasons:**
  - Matches student function (general_mgmt) with program target function (general_mgmt).
  - Moves from leadership to leadership.
  - Student seniority is 4; program requires seniority 4+.
  - Student has 17 years experience; program requires 8+ years.
  - 12 of 26 skills are new.
  - Program level is 5 vs completed level 5.

### #2 CTO — `IIMV-CTO` (64.4 / 100)
- **Weighted Breakdown:** Function Fit: `11.7/33.3` (35%) · Complement & Novelty: `22.2/27.8` (80%) · Seniority & Exp: `22.2/22.2` (100%) · Level Step: `8.3/16.7` (50%) · Goal & Industry: `redistributed` (industry=`neutral`)
- **Engine Reasons:**
  - Complements student function (general_mgmt) with technology capabilities.
  - Moves from leadership to leadership.
  - Student seniority is 4; program requires seniority 4+.
  - Student has 17 years experience; program requires 10+ years.
  - 13 of 16 skills are new.
  - Program level is 5 vs completed level 5.

---
## STU058 — Principal Product Manager
- **Profile:** Current Program: `EPSLIAI` (in_progress, 85%) | Experience: 10 yrs | Qualification: MCA (MCA - Computer Applications) | Industry: IT
- **Derived Engine Profile:** Function: `technology` | Seniority: `3` (title=3, cap=None, conf=high) | Highest Completed Level: `3`
- **Eligible Programs Evaluated:** 10 | **Gate-Blocked:** 48

| Rank | Program Family | Primary Program (code) | Institute (+ Alternatives) | Track / Target Fn / Level | Match Score |
|---:|---|---|---|---|---:|
| 1 | **Generative & Agentic AI for Leaders** (`FAM_EPGAAI`) | IIM Ranchi \| EPGAAI Batch (`IIM-Ranchi-EPGAAI`) | IIM Ranchi | `technology` / `ai` / Lvl 3 | **87.6 / 100** |
| 2 | **Technology Leadership & Innovation** (`FAM_TLI`) | Technology leadership and Innovation (`EPTLI IIT MAdras Pravartak`) | IITM Pravartak | `technology_leadership` / `technology` / Lvl 3 | **86.4 / 100** |
| 3 | **PGDMEx** (`FAM_PGDM`) | IIM-V PGDM (`PGDMEx`) | IIM Visakhapatnam (+ Goa Institute of Management, IIM Kashipur) | `management` / `general_mgmt` / Lvl 4 | **80.0 / 100** |

### #1 Generative & Agentic AI for Leaders — `IIM-Ranchi-EPGAAI` (87.6 / 100)
- **Weighted Breakdown:** Function Fit: `33.3/33.3` (100%) · Complement & Novelty: `23.8/27.8` (86%) · Seniority & Exp: `22.2/22.2` (100%) · Level Step: `8.3/16.7` (50%) · Goal & Industry: `redistributed` (industry=`neutral`)
- **Engine Reasons:**
  - Complements student function (technology) with ai capabilities.
  - Moves from management to technology.
  - Student seniority is 3; program requires seniority 2+.
  - Student has 10 years experience; program requires 5+ years.
  - 11 of 14 skills are new.
  - Program level is 3 vs completed level 3.

### #2 Technology Leadership & Innovation — `EPTLI IIT MAdras Pravartak` (86.4 / 100)
- **Weighted Breakdown:** Function Fit: `33.3/33.3` (100%) · Complement & Novelty: `22.5/27.8` (81%) · Seniority & Exp: `22.2/22.2` (100%) · Level Step: `8.3/16.7` (50%) · Goal & Industry: `redistributed` (industry=`neutral`)
- **Engine Reasons:**
  - Matches student function (technology) with program target function (technology).
  - Moves from management to technology_leadership.
  - Student seniority is 3; program requires seniority 3+.
  - Student has 10 years experience; program requires 5+ years.
  - 17 of 25 skills are new.
  - Program level is 3 vs completed level 3.

### #3 PGDMEx — `PGDMEx` (80.0 / 100)
- **Weighted Breakdown:** Function Fit: `26.7/33.3` (80%) · Complement & Novelty: `14.4/27.8` (52%) · Seniority & Exp: `22.2/22.2` (100%) · Level Step: `16.7/16.7` (100%) · Goal & Industry: `redistributed` (industry=`neutral`)
- **Engine Reasons:**
  - Broadens student function (technology) into general mgmt.
  - Moves from management to management.
  - Student seniority is 3; program requires seniority 2+.
  - Student has 10 years experience; program requires 3+ years.
  - 13 of 16 skills are new.
  - Program level is 4 vs completed level 3.

---
## STU059 — Junior Business Analyst
- **Profile:** Current Program: `IITH-SPM` (completed, 100%) | Experience: 2 yrs | Qualification: B.Com (B.Com - Accounting & Finance) | Industry: Energy
- **Derived Engine Profile:** Function: `unknown` | Seniority: `1` (title=1, cap=2, conf=high) | Highest Completed Level: `2`
- **Eligible Programs Evaluated:** 0 | **Gate-Blocked:** 58

**Result:** No strong match (0 recommendations passed eligibility & minimum score threshold).

---
## STU060 — General Manager - Data Governance
- **Profile:** Current Program: `PGDMEx` (completed, 100%) | Experience: 13 yrs | Qualification: M.Sc (M.Sc - Statistics) | Industry: Automotive
- **Derived Engine Profile:** Function: `technology` | Seniority: `4` (title=4, cap=None, conf=high) | Highest Completed Level: `4`
- **Eligible Programs Evaluated:** 17 | **Gate-Blocked:** 41

| Rank | Program Family | Primary Program (code) | Institute (+ Alternatives) | Track / Target Fn / Level | Match Score |
|---:|---|---|---|---|---:|
| 1 | **CTO** (`FAM_CTO`) | IIM-V CTO (`IIMV-CTO`) | IIM Visakhapatnam (+ IIM Ranchi, IIM Tiruchirappalli) | `leadership` / `technology` / Lvl 5 | **97.7 / 100** |
| 2 | **CDAIO** (`FAM_CDAIO`) | IIM Lucknow Chief Digital & AI Office (`IIML-CDAP`) | IIM Lucknow (+ IIM Visakhapatnam) | `leadership` / `ai` / Lvl 5 | **97.6 / 100** |
| 3 | **SMP** (`FAM_SMP`) | senior manangement program (`IIM Bodhgaya SMP`) | IIM Bodh Gaya (+ IIM Visakhapatnam, IIM Amritsar) | `management` / `general_mgmt` / Lvl 4 | **71.6 / 100** |

### #1 CTO — `IIMV-CTO` (97.7 / 100)
- **Weighted Breakdown:** Function Fit: `33.3/33.3` (100%) · Complement & Novelty: `25.5/27.8` (92%) · Seniority & Exp: `22.2/22.2` (100%) · Level Step: `16.7/16.7` (100%) · Goal & Industry: `redistributed` (industry=`neutral`)
- **Engine Reasons:**
  - Matches student function (technology) with program target function (technology).
  - Moves from management to leadership.
  - Student seniority is 4; program requires seniority 4+.
  - Student has 13 years experience; program requires 10+ years.
  - 13 of 16 skills are new.
  - Program level is 5 vs completed level 4.

### #2 CDAIO — `IIML-CDAP` (97.6 / 100)
- **Weighted Breakdown:** Function Fit: `33.3/33.3` (100%) · Complement & Novelty: `25.4/27.8` (91%) · Seniority & Exp: `22.2/22.2` (100%) · Level Step: `16.7/16.7` (100%) · Goal & Industry: `redistributed` (industry=`neutral`)
- **Engine Reasons:**
  - Complements student function (technology) with ai capabilities.
  - Moves from management to leadership.
  - Student seniority is 4; program requires seniority 4+.
  - Student has 13 years experience; program requires 7+ years.
  - 13 of 15 skills are new.
  - Program level is 5 vs completed level 4.

### #3 SMP — `IIM Bodhgaya SMP` (71.6 / 100)
- **Weighted Breakdown:** Function Fit: `26.7/33.3` (80%) · Complement & Novelty: `14.3/27.8` (52%) · Seniority & Exp: `22.2/22.2` (100%) · Level Step: `8.3/16.7` (50%) · Goal & Industry: `redistributed` (industry=`neutral`)
- **Engine Reasons:**
  - Broadens student function (technology) into general mgmt.
  - Moves from management to management.
  - Student seniority is 4; program requires seniority 3+.
  - Student has 13 years experience; program requires 5+ years.
  - 18 of 26 skills are new.
  - Program level is 4 vs completed level 4.

---
# Part 2 — Unseen Cohort 2 (`data/new_unseen.csv`, `STU061–STU070`)

## STU061 — Founder & Managing Director
- **Profile:** Current Program: `IIM-Raipur-GSLP` (completed, 100%) | Experience: 14 yrs | Qualification: MBA (MBA - General Management) | Industry: Retail
- **Derived Engine Profile:** Function: `general_mgmt` | Seniority: `5` (title=5, cap=None, conf=high) | Highest Completed Level: `4`
- **Eligible Programs Evaluated:** 18 | **Gate-Blocked:** 40

| Rank | Program Family | Primary Program (code) | Institute (+ Alternatives) | Track / Target Fn / Level | Match Score |
|---:|---|---|---|---|---:|
| 1 | **CEO** (`FAM_CEO`) | PG certificate program in CEO (`IIMR PGCEO`) | IIM Ranchi (+ IIM Visakhapatnam) | `leadership` / `general_mgmt` / Lvl 5 | **90.7 / 100** |
| 2 | **SMP** (`FAM_SMP`) | IIM-V SMP (`SMP`) | IIM Visakhapatnam (+ IIM Amritsar, IIM Bodh Gaya) | `management` / `general_mgmt` / Lvl 4 | **81.4 / 100** |
| 3 | **Family Business Management** (`FAM_FBM`) | IIMV FBM (`IIMV Family Business Management`) | IIM Visakhapatnam | `management` / `general_mgmt` / Lvl 4 | **79.6 / 100** |

### #1 CEO — `IIMR PGCEO` (90.7 / 100)
- **Weighted Breakdown:** Function Fit: `33.3/33.3` (100%) · Complement & Novelty: `18.5/27.8` (67%) · Seniority & Exp: `22.2/22.2` (100%) · Level Step: `16.7/16.7` (100%) · Goal & Industry: `redistributed` (industry=`neutral`)
- **Engine Reasons:**
  - Matches student function (general_mgmt) with program target function (general_mgmt).
  - Moves from leadership to leadership.
  - Student seniority is 5; program requires seniority 4+.
  - Student has 14 years experience; program requires 8+ years.
  - 8 of 26 skills are new.
  - Program level is 5 vs completed level 4.

### #2 SMP — `SMP` (81.4 / 100)
- **Weighted Breakdown:** Function Fit: `30.0/30.0` (100%) · Complement & Novelty: `15.6/25.0` (62%) · Seniority & Exp: `18.4/20.0` (92%) · Level Step: `7.5/15.0` (50%) · Goal & Industry: `10.0/10.0` (100%, industry=`matched`)
- **Engine Reasons:**
  - Matches student function (general_mgmt) with program target function (general_mgmt).
  - Moves from leadership to management.
  - Student seniority is 5; program requires seniority 3+.
  - Student has 14 years experience; program requires 10+ years.
  - 16 of 21 skills are new.
  - Program level is 4 vs completed level 4.

### #3 Family Business Management — `IIMV Family Business Management` (79.6 / 100)
- **Weighted Breakdown:** Function Fit: `33.3/33.3` (100%) · Complement & Novelty: `15.7/27.8` (57%) · Seniority & Exp: `22.2/22.2` (100%) · Level Step: `8.3/16.7` (50%) · Goal & Industry: `redistributed` (industry=`neutral`)
- **Engine Reasons:**
  - Matches student function (general_mgmt) with program target function (general_mgmt).
  - Moves from leadership to management.
  - Student seniority is 5; program requires seniority 4+.
  - Student has 14 years experience; program requires 8+ years.
  - 7 of 19 skills are new.
  - Program level is 4 vs completed level 4.

---
## STU062 — Senior Director - R&D
- **Profile:** Current Program: `SMP` (completed, 100%) | Experience: 15 yrs | Qualification: PhD (PhD - Chemistry) | Industry: Pharmaceuticals
- **Derived Engine Profile:** Function: `general_mgmt` | Seniority: `4` (title=4, cap=None, conf=high) | Highest Completed Level: `4`
- **Eligible Programs Evaluated:** 16 | **Gate-Blocked:** 42

| Rank | Program Family | Primary Program (code) | Institute (+ Alternatives) | Track / Target Fn / Level | Match Score |
|---:|---|---|---|---|---:|
| 1 | **CEO** (`FAM_CEO`) | PG certificate program in CEO (`IIMR PGCEO`) | IIM Ranchi (+ IIM Visakhapatnam) | `leadership` / `general_mgmt` / Lvl 5 | **94.0 / 100** |
| 2 | **GSLP** (`FAM_GSLP`) | GSLP - CEO, COO, CFO or CTO (`IIM-Raipur-GSLP`) | IIM Raipur (+ IIM Visakhapatnam) | `leadership` / `general_mgmt` / Lvl 4 | **85.9 / 100** |
| 3 | **GSMP** (`FAM_GSMP`) | XLRI GSMP \| (`XLRIJ-EDPGSM`) | XLRI | `management` / `general_mgmt` / Lvl 4 | **68.4 / 100** |

### #1 CEO — `IIMR PGCEO` (94.0 / 100)
- **Weighted Breakdown:** Function Fit: `33.3/33.3` (100%) · Complement & Novelty: `21.7/27.8` (78%) · Seniority & Exp: `22.2/22.2` (100%) · Level Step: `16.7/16.7` (100%) · Goal & Industry: `redistributed` (industry=`neutral`)
- **Engine Reasons:**
  - Matches student function (general_mgmt) with program target function (general_mgmt).
  - Moves from management to leadership.
  - Student seniority is 4; program requires seniority 4+.
  - Student has 15 years experience; program requires 8+ years.
  - 8 of 26 skills are new.
  - Program level is 5 vs completed level 4.

### #2 GSLP — `IIM-Raipur-GSLP` (85.9 / 100)
- **Weighted Breakdown:** Function Fit: `33.3/33.3` (100%) · Complement & Novelty: `22.0/27.8` (79%) · Seniority & Exp: `22.2/22.2` (100%) · Level Step: `8.3/16.7` (50%) · Goal & Industry: `redistributed` (industry=`neutral`)
- **Engine Reasons:**
  - Matches student function (general_mgmt) with program target function (general_mgmt).
  - Moves from management to leadership.
  - Student seniority is 4; program requires seniority 4+.
  - Student has 15 years experience; program requires 8+ years.
  - 5 of 15 skills are new.
  - Program level is 4 vs completed level 4.

### #3 GSMP — `XLRIJ-EDPGSM` (68.4 / 100)
- **Weighted Breakdown:** Function Fit: `33.3/33.3` (100%) · Complement & Novelty: `4.5/27.8` (16%) · Seniority & Exp: `22.2/22.2` (100%) · Level Step: `8.3/16.7` (50%) · Goal & Industry: `redistributed` (industry=`neutral`)
- **Engine Reasons:**
  - Matches student function (general_mgmt) with program target function (general_mgmt).
  - Moves from management to management.
  - Student seniority is 4; program requires seniority 4+.
  - Student has 15 years experience; program requires 10+ years.
  - 3 of 16 skills are new.
  - Program level is 4 vs completed level 4.

---
## STU063 — Lead Data Engineer
- **Profile:** Current Program: `ACPAIL` (completed, 100%) | Experience: 8 yrs | Qualification: B.Tech (B.Tech - Computer Science) | Industry: IT
- **Derived Engine Profile:** Function: `technology` | Seniority: `3` (title=2, cap=None, conf=medium) | Highest Completed Level: `2`
- **Eligible Programs Evaluated:** 13 | **Gate-Blocked:** 45

| Rank | Program Family | Primary Program (code) | Institute (+ Alternatives) | Track / Target Fn / Level | Match Score |
|---:|---|---|---|---|---:|
| 1 | **Technology Leadership & Innovation** (`FAM_TLI`) | Technology leadership and Innovation (`EPTLI IIT MAdras Pravartak`) | IITM Pravartak | `technology_leadership` / `technology` / Lvl 3 | **95.7 / 100** |
| 2 | **PGDMEx** (`FAM_PGDM`) | PGDM (`GIM`) | Goa Institute of Management (+ IIM Kashipur, IIM Visakhapatnam) | `management` / `general_mgmt` / Lvl 3 | **91.1 / 100** |
| 3 | **Strategy, Leadership & Innovation in AI** (`FAM_EPSLIAI`) | IIM V EPSLIAI (`EPSLIAI`) | IIM Visakhapatnam (+ IIM Sirmaur, IIM Visakhapatnam) | `management` / `strategy` / Lvl 3 | **90.9 / 100** |

### #1 Technology Leadership & Innovation — `EPTLI IIT MAdras Pravartak` (95.7 / 100)
- **Weighted Breakdown:** Function Fit: `33.3/33.3` (100%) · Complement & Novelty: `23.4/27.8` (84%) · Seniority & Exp: `22.2/22.2` (100%) · Level Step: `16.7/16.7` (100%) · Goal & Industry: `redistributed` (industry=`neutral`)
- **Engine Reasons:**
  - Matches student function (technology) with program target function (technology).
  - Moves from technology to technology_leadership.
  - Student seniority is 3; program requires seniority 3+.
  - Student has 8 years experience; program requires 5+ years.
  - 21 of 25 skills are new.
  - Program level is 3 vs completed level 2.

### #2 PGDMEx — `GIM` (91.1 / 100)
- **Weighted Breakdown:** Function Fit: `26.7/33.3` (80%) · Complement & Novelty: `25.6/27.8` (92%) · Seniority & Exp: `22.2/22.2` (100%) · Level Step: `16.7/16.7` (100%) · Goal & Industry: `redistributed` (industry=`neutral`)
- **Engine Reasons:**
  - Broadens student function (technology) into general mgmt.
  - Moves from technology to management.
  - Student seniority is 3; program requires seniority 2+.
  - Student has 8 years experience; program requires 3+ years.
  - 37 of 38 skills are new.
  - Program level is 3 vs completed level 2.

### #3 Strategy, Leadership & Innovation in AI — `EPSLIAI` (90.9 / 100)
- **Weighted Breakdown:** Function Fit: `24.0/30.0` (80%) · Complement & Novelty: `21.9/25.0` (87%) · Seniority & Exp: `20.0/20.0` (100%) · Level Step: `15.0/15.0` (100%) · Goal & Industry: `10.0/10.0` (100%, industry=`matched`)
- **Engine Reasons:**
  - Broadens student function (technology) into strategy.
  - Moves from technology to management.
  - Student seniority is 3; program requires seniority 3+.
  - Student has 8 years experience; program requires 5+ years.
  - 17 of 21 skills are new.
  - Program level is 3 vs completed level 2.

---
## STU064 — Director - Marketing
- **Profile:** Current Program: `IIMV-EAGL` (completed, 100%) | Experience: 13 yrs | Qualification: MBA (MBA - Marketing) | Industry: FMCG
- **Derived Engine Profile:** Function: `general_mgmt` | Seniority: `4` (title=4, cap=None, conf=high) | Highest Completed Level: `2`
- **Eligible Programs Evaluated:** 22 | **Gate-Blocked:** 36

| Rank | Program Family | Primary Program (code) | Institute (+ Alternatives) | Track / Target Fn / Level | Match Score |
|---:|---|---|---|---|---:|
| 1 | **Strategy & Leadership (S&L)** (`FAM_EPSL`) | XLRI S&L (`EPSL`) | XLRI (+ IIM Ranchi, IIT Hyderabad) | `management` / `strategy` / Lvl 3 | **96.0 / 100** |
| 2 | **Strategy, Leadership & Innovation in AI** (`FAM_EPSLIAI`) | IIM V EPSLIAI (`EPSLIAI`) | IIM Visakhapatnam (+ IIM Visakhapatnam, IIM Sirmaur) | `management` / `strategy` / Lvl 3 | **95.6 / 100** |
| 3 | **GSLP** (`FAM_GSLP`) | GSLP - CEO, COO, CFO or CTO (`IIM-Raipur-GSLP`) | IIM Raipur (+ IIM Visakhapatnam) | `leadership` / `general_mgmt` / Lvl 4 | **92.8 / 100** |

### #1 Strategy & Leadership (S&L) — `EPSL` (96.0 / 100)
- **Weighted Breakdown:** Function Fit: `31.7/33.3` (95%) · Complement & Novelty: `25.4/27.8` (92%) · Seniority & Exp: `22.2/22.2` (100%) · Level Step: `16.7/16.7` (100%) · Goal & Industry: `redistributed` (industry=`neutral`)
- **Engine Reasons:**
  - Broadens student function (general_mgmt) into strategy.
  - Moves from technology to management.
  - Student seniority is 4; program requires seniority 3+.
  - Student has 13 years experience; program requires 8+ years.
  - 16 of 18 skills are new.
  - Program level is 3 vs completed level 2.

### #2 Strategy, Leadership & Innovation in AI — `EPSLIAI` (95.6 / 100)
- **Weighted Breakdown:** Function Fit: `28.5/30.0` (95%) · Complement & Novelty: `22.1/25.0` (88%) · Seniority & Exp: `20.0/20.0` (100%) · Level Step: `15.0/15.0` (100%) · Goal & Industry: `10.0/10.0` (100%, industry=`matched`)
- **Engine Reasons:**
  - Broadens student function (general_mgmt) into strategy.
  - Moves from technology to management.
  - Student seniority is 4; program requires seniority 3+.
  - Student has 13 years experience; program requires 5+ years.
  - 17 of 21 skills are new.
  - Program level is 3 vs completed level 2.

### #3 GSLP — `IIM-Raipur-GSLP` (92.8 / 100)
- **Weighted Breakdown:** Function Fit: `33.3/33.3` (100%) · Complement & Novelty: `24.7/27.8` (89%) · Seniority & Exp: `22.2/22.2` (100%) · Level Step: `12.5/16.7` (75%) · Goal & Industry: `redistributed` (industry=`neutral`)
- **Engine Reasons:**
  - Matches student function (general_mgmt) with program target function (general_mgmt).
  - Moves from technology to leadership.
  - Student seniority is 4; program requires seniority 4+.
  - Student has 13 years experience; program requires 8+ years.
  - 11 of 15 skills are new.
  - Program level is 4 vs completed level 2.

---
## STU065 — VP - Human Resources
- **Profile:** Current Program: `SHRL` (completed, 100%) | Experience: 16 yrs | Qualification: MBA (MBA - Human Resources) | Industry: BFSI
- **Derived Engine Profile:** Function: `hr` | Seniority: `4` (title=4, cap=None, conf=high) | Highest Completed Level: `3`
- **Eligible Programs Evaluated:** 23 | **Gate-Blocked:** 35

| Rank | Program Family | Primary Program (code) | Institute (+ Alternatives) | Track / Target Fn / Level | Match Score |
|---:|---|---|---|---|---:|
| 1 | **GSLP** (`FAM_GSLP`) | IIMV GSLP  Specialisation - CEO ,CBO, COO , CTO , CFO (`GSL`) | IIM Visakhapatnam (+ IIM Raipur) | `leadership` / `general_mgmt` / Lvl 4 | **90.1 / 100** |
| 2 | **CHRO** (`FAM_CHRO`) | IIM Lucknow CHRO (`IIML-CXO`) | IIM Lucknow (+ IIM Visakhapatnam, IIM Ranchi) | `leadership` / `hr` / Lvl 5 | **89.2 / 100** |
| 3 | **SMP** (`FAM_SMP`) | IIM-V SMP (`SMP`) | IIM Visakhapatnam (+ IIM Amritsar, IIM Bodh Gaya, IIM Ranchi) | `management` / `general_mgmt` / Lvl 4 | **82.2 / 100** |

### #1 GSLP — `GSL` (90.1 / 100)
- **Weighted Breakdown:** Function Fit: `24.0/30.0` (80%) · Complement & Novelty: `21.1/25.0` (84%) · Seniority & Exp: `20.0/20.0` (100%) · Level Step: `15.0/15.0` (100%) · Goal & Industry: `10.0/10.0` (100%, industry=`matched`)
- **Engine Reasons:**
  - Broadens student function (hr) into general mgmt.
  - Moves from management to leadership.
  - Student seniority is 4; program requires seniority 4+.
  - Student has 16 years experience; program requires 10+ years.
  - 12 of 20 skills are new.
  - Program level is 4 vs completed level 3.

### #2 CHRO — `IIML-CXO` (89.2 / 100)
- **Weighted Breakdown:** Function Fit: `33.3/33.3` (100%) · Complement & Novelty: `21.2/27.8` (76%) · Seniority & Exp: `22.2/22.2` (100%) · Level Step: `12.5/16.7` (75%) · Goal & Industry: `redistributed` (industry=`neutral`)
- **Engine Reasons:**
  - Matches student function (hr) with program target function (hr).
  - Moves from management to leadership.
  - Student seniority is 4; program requires seniority 4+.
  - Student has 16 years experience; program requires 8+ years.
  - 6 of 17 skills are new.
  - Program level is 5 vs completed level 3.

### #3 SMP — `SMP` (82.2 / 100)
- **Weighted Breakdown:** Function Fit: `24.0/30.0` (80%) · Complement & Novelty: `13.2/25.0` (53%) · Seniority & Exp: `20.0/20.0` (100%) · Level Step: `15.0/15.0` (100%) · Goal & Industry: `10.0/10.0` (100%, industry=`matched`)
- **Engine Reasons:**
  - Broadens student function (hr) into general mgmt.
  - Moves from management to management.
  - Student seniority is 4; program requires seniority 3+.
  - Student has 16 years experience; program requires 10+ years.
  - 12 of 21 skills are new.
  - Program level is 4 vs completed level 3.

---
## STU066 — Head of FP&A
- **Profile:** Current Program: `EPSL` (completed, 100%) | Experience: 12 yrs | Qualification: CA (Chartered Accountant) | Industry: Consulting
- **Derived Engine Profile:** Function: `finance` | Seniority: `4` (title=4, cap=None, conf=high) | Highest Completed Level: `3`
- **Eligible Programs Evaluated:** 24 | **Gate-Blocked:** 34

| Rank | Program Family | Primary Program (code) | Institute (+ Alternatives) | Track / Target Fn / Level | Match Score |
|---:|---|---|---|---|---:|
| 1 | **GSLP** (`FAM_GSLP`) | IIMV GSLP  Specialisation - CEO ,CBO, COO , CTO , CFO (`GSL`) | IIM Visakhapatnam (+ IIM Raipur) | `leadership` / `general_mgmt` / Lvl 4 | **88.8 / 100** |
| 2 | **CEO** (`FAM_CEO`) | PG certificate program in CEO (`IIMR PGCEO`) | IIM Ranchi (+ IIM Visakhapatnam) | `leadership` / `general_mgmt` / Lvl 5 | **84.5 / 100** |
| 3 | **CFO** (`FAM_CFO`) | PG certificate program in CFO (`IIMR PGCFO`) | IIM Ranchi (+ IIM Visakhapatnam) | `management` / `finance` / Lvl 5 | **83.7 / 100** |

### #1 GSLP — `GSL` (88.8 / 100)
- **Weighted Breakdown:** Function Fit: `24.0/30.0` (80%) · Complement & Novelty: `19.8/25.0` (79%) · Seniority & Exp: `20.0/20.0` (100%) · Level Step: `15.0/15.0` (100%) · Goal & Industry: `10.0/10.0` (100%, industry=`matched`)
- **Engine Reasons:**
  - Broadens student function (finance) into general mgmt.
  - Moves from management to leadership.
  - Student seniority is 4; program requires seniority 4+.
  - Student has 12 years experience; program requires 10+ years.
  - 10 of 20 skills are new.
  - Program level is 4 vs completed level 3.

### #2 CEO — `IIMR PGCEO` (84.5 / 100)
- **Weighted Breakdown:** Function Fit: `26.7/33.3` (80%) · Complement & Novelty: `23.1/27.8` (83%) · Seniority & Exp: `22.2/22.2` (100%) · Level Step: `12.5/16.7` (75%) · Goal & Industry: `redistributed` (industry=`neutral`)
- **Engine Reasons:**
  - Broadens student function (finance) into general mgmt.
  - Moves from management to leadership.
  - Student seniority is 4; program requires seniority 4+.
  - Student has 12 years experience; program requires 8+ years.
  - 11 of 26 skills are new.
  - Program level is 5 vs completed level 3.

### #3 CFO — `IIMR PGCFO` (83.7 / 100)
- **Weighted Breakdown:** Function Fit: `33.3/33.3` (100%) · Complement & Novelty: `15.7/27.8` (56%) · Seniority & Exp: `22.2/22.2` (100%) · Level Step: `12.5/16.7` (75%) · Goal & Industry: `redistributed` (industry=`neutral`)
- **Engine Reasons:**
  - Matches student function (finance) with program target function (finance).
  - Moves from management to management.
  - Student seniority is 4; program requires seniority 4+.
  - Student has 12 years experience; program requires 8+ years.
  - 30 of 39 skills are new.
  - Program level is 5 vs completed level 3.

---
## STU067 — Principal Software Architect
- **Profile:** Current Program: `IIML-EPSPML` (in_progress, 90%) | Experience: 11 yrs | Qualification: M.Tech (M.Tech - Computer Science) | Industry: IT
- **Derived Engine Profile:** Function: `technology` | Seniority: `3` (title=3, cap=None, conf=high) | Highest Completed Level: `3`
- **Eligible Programs Evaluated:** 13 | **Gate-Blocked:** 45

| Rank | Program Family | Primary Program (code) | Institute (+ Alternatives) | Track / Target Fn / Level | Match Score |
|---:|---|---|---|---|---:|
| 1 | **Generative & Agentic AI for Leaders** (`FAM_EPGAAI`) | IIM Ranchi \| EPGAAI Batch (`IIM-Ranchi-EPGAAI`) | IIM Ranchi | `technology` / `ai` / Lvl 3 | **87.9 / 100** |
| 2 | **Technology Leadership & Innovation** (`FAM_TLI`) | Technology leadership and Innovation (`EPTLI IIT MAdras Pravartak`) | IITM Pravartak | `technology_leadership` / `technology` / Lvl 3 | **87.1 / 100** |
| 3 | **SMP** (`FAM_SMP`) | IIM-V SMP (`SMP`) | IIM Visakhapatnam (+ IIM Bodh Gaya, IIM Amritsar, IIM Ranchi) | `management` / `general_mgmt` / Lvl 4 | **82.3 / 100** |

### #1 Generative & Agentic AI for Leaders — `IIM-Ranchi-EPGAAI` (87.9 / 100)
- **Weighted Breakdown:** Function Fit: `33.3/33.3` (100%) · Complement & Novelty: `24.0/27.8` (86%) · Seniority & Exp: `22.2/22.2` (100%) · Level Step: `8.3/16.7` (50%) · Goal & Industry: `redistributed` (industry=`neutral`)
- **Engine Reasons:**
  - Complements student function (technology) with ai capabilities.
  - Moves from management to technology.
  - Student seniority is 3; program requires seniority 2+.
  - Student has 11 years experience; program requires 5+ years.
  - 11 of 14 skills are new.
  - Program level is 3 vs completed level 3.

### #2 Technology Leadership & Innovation — `EPTLI IIT MAdras Pravartak` (87.1 / 100)
- **Weighted Breakdown:** Function Fit: `33.3/33.3` (100%) · Complement & Novelty: `23.2/27.8` (84%) · Seniority & Exp: `22.2/22.2` (100%) · Level Step: `8.3/16.7` (50%) · Goal & Industry: `redistributed` (industry=`neutral`)
- **Engine Reasons:**
  - Matches student function (technology) with program target function (technology).
  - Moves from management to technology_leadership.
  - Student seniority is 3; program requires seniority 3+.
  - Student has 11 years experience; program requires 5+ years.
  - 20 of 25 skills are new.
  - Program level is 3 vs completed level 3.

### #3 SMP — `SMP` (82.3 / 100)
- **Weighted Breakdown:** Function Fit: `24.0/30.0` (80%) · Complement & Novelty: `13.3/25.0` (53%) · Seniority & Exp: `20.0/20.0` (100%) · Level Step: `15.0/15.0` (100%) · Goal & Industry: `10.0/10.0` (100%, industry=`matched`)
- **Engine Reasons:**
  - Broadens student function (technology) into general mgmt.
  - Moves from management to management.
  - Student seniority is 3; program requires seniority 3+.
  - Student has 11 years experience; program requires 10+ years.
  - 13 of 21 skills are new.
  - Program level is 4 vs completed level 3.

---
## STU068 — R&D Manager - AI Systems
- **Profile:** Current Program: `EPGAIL` (completed, 100%) | Experience: 9 yrs | Qualification: M.Tech (M.Tech - Artificial Intelligence) | Industry: IT
- **Derived Engine Profile:** Function: `technology` | Seniority: `3` (title=3, cap=None, conf=high) | Highest Completed Level: `2`
- **Eligible Programs Evaluated:** 12 | **Gate-Blocked:** 46

| Rank | Program Family | Primary Program (code) | Institute (+ Alternatives) | Track / Target Fn / Level | Match Score |
|---:|---|---|---|---|---:|
| 1 | **Technology Leadership & Innovation** (`FAM_TLI`) | Technology leadership and Innovation (`EPTLI IIT MAdras Pravartak`) | IITM Pravartak | `technology_leadership` / `technology` / Lvl 3 | **96.4 / 100** |
| 2 | **Strategy, Leadership & Innovation in AI** (`FAM_EPSLIAI`) | IIM V EPSLIAI (`EPSLIAI`) | IIM Visakhapatnam (+ IIM Sirmaur, IIM Visakhapatnam) | `management` / `strategy` / Lvl 3 | **91.3 / 100** |
| 3 | **Strategy & Leadership (S&L)** (`FAM_EPSL`) | XLRI S&L (`EPSL`) | XLRI (+ IIM Ranchi, IIT Hyderabad) | `management` / `strategy` / Lvl 3 | **91.0 / 100** |

### #1 Technology Leadership & Innovation — `EPTLI IIT MAdras Pravartak` (96.4 / 100)
- **Weighted Breakdown:** Function Fit: `33.3/33.3` (100%) · Complement & Novelty: `24.2/27.8` (87%) · Seniority & Exp: `22.2/22.2` (100%) · Level Step: `16.7/16.7` (100%) · Goal & Industry: `redistributed` (industry=`neutral`)
- **Engine Reasons:**
  - Matches student function (technology) with program target function (technology).
  - Moves from technology to technology_leadership.
  - Student seniority is 3; program requires seniority 3+.
  - Student has 9 years experience; program requires 5+ years.
  - 23 of 25 skills are new.
  - Program level is 3 vs completed level 2.

### #2 Strategy, Leadership & Innovation in AI — `EPSLIAI` (91.3 / 100)
- **Weighted Breakdown:** Function Fit: `24.0/30.0` (80%) · Complement & Novelty: `22.3/25.0` (89%) · Seniority & Exp: `20.0/20.0` (100%) · Level Step: `15.0/15.0` (100%) · Goal & Industry: `10.0/10.0` (100%, industry=`matched`)
- **Engine Reasons:**
  - Broadens student function (technology) into strategy.
  - Moves from technology to management.
  - Student seniority is 3; program requires seniority 3+.
  - Student has 9 years experience; program requires 5+ years.
  - 17 of 21 skills are new.
  - Program level is 3 vs completed level 2.

### #3 Strategy & Leadership (S&L) — `EPSL` (91.0 / 100)
- **Weighted Breakdown:** Function Fit: `26.7/33.3` (80%) · Complement & Novelty: `25.4/27.8` (92%) · Seniority & Exp: `22.2/22.2` (100%) · Level Step: `16.7/16.7` (100%) · Goal & Industry: `redistributed` (industry=`neutral`)
- **Engine Reasons:**
  - Broadens student function (technology) into strategy.
  - Moves from technology to management.
  - Student seniority is 3; program requires seniority 3+.
  - Student has 9 years experience; program requires 8+ years.
  - 17 of 18 skills are new.
  - Program level is 3 vs completed level 2.

---
## STU069 — Assistant Manager - Operations
- **Profile:** Current Program: `IITH-SPM` (completed, 100%) | Experience: 4 yrs | Qualification: B.Tech (B.Tech - Mechanical Engineering) | Industry: Manufacturing
- **Derived Engine Profile:** Function: `operations` | Seniority: `3` (title=3, cap=3, conf=high) | Highest Completed Level: `2`
- **Eligible Programs Evaluated:** 5 | **Gate-Blocked:** 53

| Rank | Program Family | Primary Program (code) | Institute (+ Alternatives) | Track / Target Fn / Level | Match Score |
|---:|---|---|---|---|---:|
| 1 | **Leadership with AI (EPLAI)** (`FAM_EPLAI`) | Professional certificate program in leadership with AI (`IITK E&ICT PCPLAI`) | IIT Kanpur (+ IIT Kanpur, IIM Tiruchirappalli, IIM Sirmaur) | `leadership` / `ai` / Lvl 2 | **78.7 / 100** |
| 2 | **Strategy & Leadership (S&L)** (`FAM_EPSL`) | IIT-H ECP Design Thinking & Innovation for SL (`IITH-EPDTI`) | IIT Hyderabad | `management` / `innovation` / Lvl 2 | **65.2 / 100** |

### #1 Leadership with AI (EPLAI) — `IITK E&ICT PCPLAI` (78.7 / 100)
- **Weighted Breakdown:** Function Fit: `18.0/30.0` (60%) · Complement & Novelty: `23.2/25.0` (93%) · Seniority & Exp: `20.0/20.0` (100%) · Level Step: `7.5/15.0` (50%) · Goal & Industry: `10.0/10.0` (100%, industry=`matched`)
- **Engine Reasons:**
  - Complements student function (operations) with ai capabilities.
  - Moves from management to leadership.
  - Student seniority is 3; program requires seniority 2+.
  - Student has 4 years experience; program requires 1+ years.
  - 11 of 17 skills are new.
  - Program level is 2 vs completed level 2.

### #2 Strategy & Leadership (S&L) — `IITH-EPDTI` (65.2 / 100)
- **Weighted Breakdown:** Function Fit: `20.0/33.3` (60%) · Complement & Novelty: `14.6/27.8` (53%) · Seniority & Exp: `22.2/22.2` (100%) · Level Step: `8.3/16.7` (50%) · Goal & Industry: `redistributed` (industry=`neutral`)
- **Engine Reasons:**
  - Broadens student function (operations) into innovation.
  - Moves from management to management.
  - Student seniority is 3; program requires seniority 2+.
  - Student has 4 years experience; program requires 1+ years.
  - 12 of 16 skills are new.
  - Program level is 2 vs completed level 2.

---
## STU070 — General Manager - IT Infrastructure
- **Profile:** Current Program: `PGDMEx` (completed, 100%) | Experience: 14 yrs | Qualification: B.E. (B.E. - Computer Engineering) | Industry: BFSI
- **Derived Engine Profile:** Function: `technology` | Seniority: `4` (title=4, cap=None, conf=high) | Highest Completed Level: `4`
- **Eligible Programs Evaluated:** 17 | **Gate-Blocked:** 41

| Rank | Program Family | Primary Program (code) | Institute (+ Alternatives) | Track / Target Fn / Level | Match Score |
|---:|---|---|---|---|---:|
| 1 | **CTO** (`FAM_CTO`) | IIM-V CTO (`IIMV-CTO`) | IIM Visakhapatnam (+ IIM Ranchi, IIM Tiruchirappalli) | `leadership` / `technology` / Lvl 5 | **97.7 / 100** |
| 2 | **CDAIO** (`FAM_CDAIO`) | IIM Lucknow Chief Digital & AI Office (`IIML-CDAP`) | IIM Lucknow (+ IIM Visakhapatnam) | `leadership` / `ai` / Lvl 5 | **97.6 / 100** |
| 3 | **SMP** (`FAM_SMP`) | senior manangement program (`IIM Bodhgaya SMP`) | IIM Bodh Gaya (+ IIM Visakhapatnam, IIM Amritsar) | `management` / `general_mgmt` / Lvl 4 | **71.6 / 100** |

### #1 CTO — `IIMV-CTO` (97.7 / 100)
- **Weighted Breakdown:** Function Fit: `33.3/33.3` (100%) · Complement & Novelty: `25.5/27.8` (92%) · Seniority & Exp: `22.2/22.2` (100%) · Level Step: `16.7/16.7` (100%) · Goal & Industry: `redistributed` (industry=`neutral`)
- **Engine Reasons:**
  - Matches student function (technology) with program target function (technology).
  - Moves from management to leadership.
  - Student seniority is 4; program requires seniority 4+.
  - Student has 14 years experience; program requires 10+ years.
  - 13 of 16 skills are new.
  - Program level is 5 vs completed level 4.

### #2 CDAIO — `IIML-CDAP` (97.6 / 100)
- **Weighted Breakdown:** Function Fit: `33.3/33.3` (100%) · Complement & Novelty: `25.4/27.8` (91%) · Seniority & Exp: `22.2/22.2` (100%) · Level Step: `16.7/16.7` (100%) · Goal & Industry: `redistributed` (industry=`neutral`)
- **Engine Reasons:**
  - Complements student function (technology) with ai capabilities.
  - Moves from management to leadership.
  - Student seniority is 4; program requires seniority 4+.
  - Student has 14 years experience; program requires 7+ years.
  - 13 of 15 skills are new.
  - Program level is 5 vs completed level 4.

### #3 SMP — `IIM Bodhgaya SMP` (71.6 / 100)
- **Weighted Breakdown:** Function Fit: `26.7/33.3` (80%) · Complement & Novelty: `14.3/27.8` (52%) · Seniority & Exp: `22.2/22.2` (100%) · Level Step: `8.3/16.7` (50%) · Goal & Industry: `redistributed` (industry=`neutral`)
- **Engine Reasons:**
  - Broadens student function (technology) into general mgmt.
  - Moves from management to management.
  - Student seniority is 4; program requires seniority 3+.
  - Student has 14 years experience; program requires 5+ years.
  - 18 of 26 skills are new.
  - Program level is 4 vs completed level 4.

---
