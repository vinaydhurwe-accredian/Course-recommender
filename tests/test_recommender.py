"""Unit tests for the ProgramMatch AI rule-based recommendation engine."""
import json
import tempfile
import unittest
from pathlib import Path
import pandas as pd

from config import RECOMMENDATION_CONFIG
from src.config_loader import get_config_versions, load_all_configs
from src.data_loader import load_programs_data, load_students_data
from src.data_validator import validate_programs_catalog
from src.recommender import (
    CourseRecommender,
    derive_student_function,
    derive_student_seniority,
    derive_student_seniority_details,
    evaluate_program_eligibility,
    extract_student_profile,
    filter_candidate_programs,
    normalize_weights,
    parse_qualification_ordinal,
    rank_candidate_programs,
    rerank_candidates,
)


class TestProgramMatchEngine(unittest.TestCase):
    """Comprehensive unit tests covering config loading, validation, gates, scoring, re-ranking, templates, and logging."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.programs_df = load_programs_data(clean=True, validate=True)
        cls.students_df = load_students_data(clean=True)
        cls.configs = load_all_configs()
        cls.recommender = CourseRecommender(
            cls.programs_df, config=RECOMMENDATION_CONFIG, enable_logging=False
        )

    def _program_row(self, code: str) -> pd.Series:
        return self.programs_df[self.programs_df["program_code"] == code].iloc[0]

    # ------------------------------------------------------------------
    # 1. Versioned YAML configs & weights redistribution
    # ------------------------------------------------------------------
    def test_yaml_configs_have_versions_and_weights_sum_to_100(self) -> None:
        versions = get_config_versions()
        self.assertEqual(
            set(versions.keys()),
            {"weights", "designation_map", "track_transition", "function_fit"},
        )
        for name, ver in versions.items():
            self.assertTrue(ver, f"Config {name} missing version")

        w_with_goal = normalize_weights(has_goal_text=True, configs=self.configs)
        self.assertAlmostEqual(w_with_goal["function_fit"], 30.0, places=4)
        self.assertAlmostEqual(w_with_goal["complement_and_novelty"], 25.0, places=4)
        self.assertAlmostEqual(w_with_goal["seniority_and_experience"], 20.0, places=4)
        self.assertAlmostEqual(w_with_goal["level_step"], 15.0, places=4)
        self.assertAlmostEqual(w_with_goal["goal_and_industry"], 10.0, places=4)
        self.assertAlmostEqual(sum(w_with_goal.values()), 100.0, places=4)

        w_no_goal = normalize_weights(has_goal_text=False, configs=self.configs)
        self.assertAlmostEqual(w_no_goal["function_fit"], 30.0 / 0.90, places=4)
        self.assertAlmostEqual(w_no_goal["complement_and_novelty"], 25.0 / 0.90, places=4)
        self.assertAlmostEqual(w_no_goal["seniority_and_experience"], 20.0 / 0.90, places=4)
        self.assertAlmostEqual(w_no_goal["level_step"], 15.0 / 0.90, places=4)
        self.assertAlmostEqual(w_no_goal["goal_and_industry"], 0.0, places=4)
        self.assertAlmostEqual(sum(w_no_goal.values()), 100.0, places=4)

    def test_goal_redistribution_and_signals_summary(self) -> None:
        student_no_goal = self.students_df[self.students_df["student_id"] == "STU014"].iloc[0].copy()
        eval_no = self.recommender.evaluate_student_recommendations(student_no_goal)
        self.assertFalse(eval_no["has_goal_text"])
        self.assertEqual(eval_no["signals_summary"], "based on 4 signals")
        self.assertIsNone(eval_no["recommendations"][0]["goal_and_industry_score"])

        student_with_goal = student_no_goal.copy()
        student_with_goal["goal_text"] = "Become Chief Human Resources Officer leading workforce strategy"
        eval_yes = self.recommender.evaluate_student_recommendations(student_with_goal)
        self.assertTrue(eval_yes["has_goal_text"])
        self.assertEqual(eval_yes["signals_summary"], "based on 5 signals")
        self.assertIsNotNone(eval_yes["recommendations"][0]["goal_and_industry_score"])

    # ------------------------------------------------------------------
    # 2. Derived student fields
    # ------------------------------------------------------------------
    def test_derived_function_priority_and_unknown(self) -> None:
        self.assertEqual(derive_student_function("General Manager - Operations"), "operations")
        self.assertEqual(derive_student_function("HR Director"), "hr")
        self.assertEqual(derive_student_function("Learning & Development Head"), "hr")
        self.assertEqual(derive_student_function("Chief Financial Controller"), "finance")
        self.assertEqual(derive_student_function("Head - Project Management Office"), "project_mgmt")
        self.assertEqual(derive_student_function("Head of AI Engineering"), "technology")
        self.assertEqual(derive_student_function("Managing Director"), "general_mgmt")
        self.assertEqual(derive_student_function("Recent Graduate"), "unknown")
        self.assertEqual(derive_student_function(None), "unknown")

    def test_derived_seniority_and_experience_caps(self) -> None:
        # CXO with 18 yrs -> 5
        lvl, title_lvl, cap = derive_student_seniority("Chief Technology Officer", 18.0)
        self.assertEqual((lvl, title_lvl, cap), (5, 5, None))
        # VP with 15 yrs -> 4 (NOT 5 from 'president')
        lvl, title_lvl, cap = derive_student_seniority("Senior Vice President", 16.0)
        self.assertEqual((lvl, title_lvl, cap), (4, 4, None))
        # Director with 6 yrs -> capped at 3 (< 8 yrs)
        lvl, title_lvl, cap = derive_student_seniority("HR Director", 6.0)
        self.assertEqual((lvl, title_lvl, cap), (3, 4, 3))
        # Manager with 3 yrs -> capped at 2 (< 4 yrs)
        lvl, title_lvl, cap = derive_student_seniority("Senior Manager", 3.0)
        self.assertEqual((lvl, title_lvl, cap), (2, 3, 2))
        # Analyst with 4 yrs -> title 1 < cap 3 -> 1, confidence=high
        lvl, title_lvl, cap, conf = derive_student_seniority_details("Business Intelligence Analyst", 4.0)
        self.assertEqual((lvl, title_lvl, cap, conf), (1, 1, 3, "high"))

        # Experience floor promotion: >= 10 yrs and title_level <= 2 -> seniority_level=3, seniority_confidence='low'
        lvl, title_lvl, cap, conf = derive_student_seniority_details("AI Transformation Lead", 11.0)
        self.assertEqual((lvl, title_lvl, cap, conf), (3, 2, None, "low"))

        # Under 10 yrs with title_level=2 -> stays 2, confidence='high'
        lvl, title_lvl, cap, conf = derive_student_seniority_details("Finance Business Partner", 8.0)
        self.assertEqual((lvl, title_lvl, cap, conf), (2, 2, None, "high"))

    def test_in_progress_80_percent_treated_as_completed(self) -> None:
        stu_82 = pd.Series(
            {
                "student_id": "STU_IP82",
                "current_program_code": "CDAIO",  # level_rank = 4
                "enrollment_status": "in_progress (82%)",
                "qualification": "MBA",
                "experience_years": 12,
                "designation": "VP - Technology",
                "current_industry": "IT",
            }
        )
        prof_82 = extract_student_profile(stu_82, self.programs_df, self.configs)
        expected_cdaio_lvl = int(self._program_row("CDAIO")["level_rank"])
        self.assertEqual(prof_82["highest_completed_level"], expected_cdaio_lvl)
        self.assertIn("technology", prof_82["known_domains"])
        self.assertIn("leadership", prof_82["known_tracks"])

        stu_70 = stu_82.copy()
        stu_70["enrollment_status"] = "in_progress (70%)"
        prof_70 = extract_student_profile(stu_70, self.programs_df, self.configs)
        self.assertIsNone(prof_70["highest_completed_level"])
        # Still enrolled, so Gate 1 must still exclude CDAIO and FAM_CDAIO
        self.assertIn("CDAIO", prof_70["enrolled_program_codes"])
        self.assertIn("FAM_CDAIO", prof_70["enrolled_family_ids"])

    # ------------------------------------------------------------------
    # 3. Required Unit Tests for EVERY Eligibility Gate
    # ------------------------------------------------------------------
    def test_gate_1_completed_program_and_same_family(self) -> None:
        stu = pd.Series(
            {
                "student_id": "STU_G1",
                "current_program_code": "IIML-CXO",  # FAM_CHRO
                "enrollment_status": "completed",
                "completion_percentage": 100,
                "qualification": "MBA",
                "experience_years": 15,
                "designation": "HR Director",
                "current_industry": "IT",
            }
        )
        profile = extract_student_profile(stu, self.programs_df, self.configs)

        # Same exact program blocked
        ok_same, fails_same, _ = evaluate_program_eligibility(
            profile, self._program_row("IIML-CXO"), self.configs
        )
        self.assertFalse(ok_same)
        self.assertEqual(fails_same[0]["gate"], "completed_or_enrolled_program")

        # Sibling program in same family (FAM_CHRO: IIMR-CHRO & CHRO) blocked
        ok_fam, fails_fam, _ = evaluate_program_eligibility(
            profile, self._program_row("IIMR-CHRO"), self.configs
        )
        self.assertFalse(ok_fam)
        self.assertEqual(fails_fam[0]["gate"], "same_program_family")

    def test_gate_2_same_function_downgrade_vs_complement_and_equal_level(self) -> None:
        # Technology leader who completed CDAIO (level 4, technology)
        tech_stu = pd.Series(
            {
                "student_id": "STU_G2_TECH",
                "current_program_code": "IIML-CDAP",  # FAM_CDAIO, lvl 4, technology
                "enrollment_status": "completed",
                "completion_percentage": 100,
                "qualification": "M.Tech",
                "experience_years": 12,
                "designation": "VP - Technology",  # seniority 4, function=technology
                "current_industry": "IT",
            }
        )
        tech_prof = extract_student_profile(tech_stu, self.programs_df, self.configs)

        # Lower-level same-function program (IIMV-EPLAI, lvl 2, technology) -> BLOCKED
        ok_down, fails_down, _ = evaluate_program_eligibility(
            tech_prof, self._program_row("IIMV-EPLAI"), self.configs
        )
        self.assertFalse(ok_down)
        self.assertTrue(any(f["gate"] == "same_function_downgrade" for f in fails_down))

        # Equal-level same-function program (IIMV-CTO, lvl 4, technology) -> ALLOWED
        ok_eq, _, _ = evaluate_program_eligibility(
            tech_prof, self._program_row("IIMV-CTO"), self.configs
        )
        self.assertTrue(ok_eq)

        # 1 level below highest_completed_level (lvl 4 COO after lvl 5 GSMP) -> ALLOWED under downgrade_tolerance=1
        ops_stu = pd.Series(
            {
                "student_id": "STU_G2_OPS",
                "current_program_code": "XLRIJ-EDPGSM",  # lvl 5
                "enrollment_status": "completed",
                "completion_percentage": 100,
                "qualification": "MBA",
                "experience_years": 17,
                "designation": "Director - Operations",  # seniority 4, function=operations
                "current_industry": "Retail",
            }
        )
        ops_prof = extract_student_profile(ops_stu, self.programs_df, self.configs)
        ok_tol1, _, _ = evaluate_program_eligibility(
            ops_prof, self._program_row("IIM-Kashipur-COO"), self.configs
        )
        self.assertTrue(ok_tol1)

        # 2+ levels below highest_completed_level (lvl 3 IIMR-SM after lvl 5 CEO for general_mgmt) -> BLOCKED
        gm_stu = pd.Series(
            {
                "student_id": "STU_G2_GM",
                "current_program_code": "IIMV-CEO",  # lvl 5
                "enrollment_status": "completed",
                "completion_percentage": 100,
                "qualification": "MBA",
                "experience_years": 17,
                "designation": "Director - Corporate Strategy",  # seniority 4, function=general_mgmt
                "current_industry": "Energy",
            }
        )
        gm_prof = extract_student_profile(gm_stu, self.programs_df, self.configs)
        ok_tol2, fails_tol2, _ = evaluate_program_eligibility(
            gm_prof, self._program_row("IIMR-SM"), self.configs
        )
        self.assertFalse(ok_tol2)
        self.assertTrue(any(f["gate"] == "same_function_downgrade" for f in fails_tol2))

        # Lower-level different-function complement for HR leader (completed CHRO lvl 4 -> EPLAI lvl 2 technology) -> ALLOWED
        hr_stu = pd.Series(
            {
                "student_id": "STU_G2_HR",
                "current_program_code": "CHRO",  # lvl 4, hr
                "enrollment_status": "completed",
                "completion_percentage": 100,
                "qualification": "MBA",
                "experience_years": 12,
                "designation": "HR Director",  # seniority 4, function=hr
                "current_industry": "IT",
            }
        )
        hr_prof = extract_student_profile(hr_stu, self.programs_df, self.configs)
        ok_comp, _, _ = evaluate_program_eligibility(
            hr_prof, self._program_row("IIMV-EPLAI"), self.configs
        )
        self.assertTrue(ok_comp)

    def test_gate_3_seniority_above_max_c_suite_vs_smp(self) -> None:
        csuite = pd.Series(
            {
                "student_id": "STU_G3_CXO",
                "current_program_code": "IIMV-CTO",
                "enrollment_status": "completed",
                "completion_percentage": 100,
                "qualification": "B.Tech",
                "experience_years": 20,
                "designation": "Chief Technology Officer",  # seniority 5
                "current_industry": "IT",
            }
        )
        prof = extract_student_profile(csuite, self.programs_df, self.configs)
        self.assertEqual(prof["seniority_level"], 5)

        # When optional max_seniority_level=4 is present -> must be blocked for C-suite (seniority 5)
        smp_capped = self._program_row("SMP").copy()
        smp_capped["max_seniority_level"] = 4
        ok_smp, fails_smp, _ = evaluate_program_eligibility(
            prof, smp_capped, self.configs
        )
        self.assertFalse(ok_smp)
        self.assertTrue(any(f["gate"] == "seniority_above_max" for f in fails_smp))

        # When max_seniority_level is omitted in catalogue -> allowed if student meets min_seniority_level
        ok_gslp, _, _ = evaluate_program_eligibility(
            prof, self._program_row("IIM-Raipur-GSLP"), self.configs
        )
        self.assertTrue(ok_gslp)

    def test_gate_4_experience_floor_and_min_experience(self) -> None:
        # Student with 3 years exp (< 5 yr floor) and Senior title (seniority 2)
        junior_senior = pd.Series(
            {
                "student_id": "STU_G4",
                "current_program_code": "IITH-SPM",
                "enrollment_status": "completed",
                "completion_percentage": 100,
                "qualification": "B.Tech",
                "experience_years": 3,
                "designation": "Senior Software Engineer",  # seniority 2
                "current_industry": "IT",
            }
        )
        prof = extract_student_profile(junior_senior, self.programs_df, self.configs)

        # PGDMEx has level_rank=3 (executive) & min_exp=3 -> blocked by <5 yr executive floor
        ok_pgdm, fails_pgdm, _ = evaluate_program_eligibility(
            prof, self._program_row("PGDMEx"), self.configs
        )
        self.assertFalse(ok_pgdm)
        self.assertTrue(any(f["gate"] == "experience_floor_executive" for f in fails_pgdm))

        # IIMV-EPLAI has min_exp=5 -> blocked by below_minimum_experience
        ok_eplai, fails_eplai, _ = evaluate_program_eligibility(
            prof, self._program_row("IIMV-EPLAI"), self.configs
        )
        self.assertFalse(ok_eplai)
        self.assertTrue(any(f["gate"] == "below_minimum_experience" for f in fails_eplai))

        # Blank minimum_experience_years skips min_exp check and emits warning
        acpail_blank = self._program_row("ACPAIL").copy()
        acpail_blank["minimum_experience_years"] = None
        ok_acpail, _, warns_acpail = evaluate_program_eligibility(
            prof, acpail_blank, self.configs
        )
        self.assertTrue(ok_acpail)
        self.assertTrue(any("blank minimum_experience_years" in w for w in warns_acpail))

    def test_gate_5_qualification_ordinal_and_warnings(self) -> None:
        self.assertEqual(parse_qualification_ordinal("Diploma"), 1)
        self.assertEqual(parse_qualification_ordinal("B.Tech"), 2)
        self.assertEqual(parse_qualification_ordinal("MBA"), 3)
        self.assertEqual(parse_qualification_ordinal("PhD"), 4)
        # Program 'Graduate or Postgraduate' must parse to min=2, NOT 3
        self.assertEqual(
            parse_qualification_ordinal("Graduate or Postgraduate (minimum 50% marks)", mode="min"),
            2,
        )

        diploma_stu = pd.Series(
            {
                "student_id": "STU_G5",
                "current_program_code": "IITH-SPM",
                "enrollment_status": "completed",
                "completion_percentage": 100,
                "qualification": "Diploma",
                "experience_years": 12,
                "designation": "Director - Operations",
                "current_industry": "Manufacturing",
            }
        )
        prof = extract_student_profile(diploma_stu, self.programs_df, self.configs)
        ok_gslp, fails_gslp, _ = evaluate_program_eligibility(
            prof, self._program_row("IIM-Raipur-GSLP"), self.configs
        )
        self.assertFalse(ok_gslp)
        self.assertTrue(any(f["gate"] == "below_qualification_min" for f in fails_gslp))

        # Blank qualification_level_min skips gate and warns
        trichy_blank = self._program_row("IIM-TRICHY-CTO").copy()
        trichy_blank["qualification_level_min"] = None
        ok_trichy, _, warns_trichy = evaluate_program_eligibility(
            prof, trichy_blank, self.configs
        )
        self.assertTrue(any("blank qualification_level_min" in w for w in warns_trichy))

    # ------------------------------------------------------------------
    # 4. Re-ranking: family collapse, track cap, tiebreak, min threshold
    # ------------------------------------------------------------------
    def test_family_collapse_and_institute_alternatives(self) -> None:
        hr_dir = self.students_df[self.students_df["student_id"] == "STU014"].iloc[0]
        res = self.recommender.evaluate_student_recommendations(hr_dir)
        recs = res["recommendations"]
        self.assertGreaterEqual(len(recs), 1)
        # CHRO family should appear in top 3 with multiple institute alternatives
        chro_recs = [r for r in recs if r["program_family_id"] == "FAM_CHRO"]
        self.assertEqual(len(chro_recs), 1)
        self.assertGreaterEqual(len(chro_recs[0]["institute_alternatives"]), 1)
        self.assertIn("CHRO:", chro_recs[0]["program_family_display"])
        # No duplicate families in top 3
        fams = [r["program_family_id"] for r in recs]
        self.assertEqual(len(fams), len(set(fams)))

    def test_rerank_track_cap_tiebreak_and_min_threshold(self) -> None:
        synthetic = [
            {
                "program_code": "P_B",
                "program_name": "B",
                "program_family_id": "FAM_B",
                "program_family_label": "B",
                "institute": "Inst B",
                "career_track": "leadership",
                "score": 80.0,
                "level_rank_gap": 1,
            },
            {
                "program_code": "P_A",
                "program_name": "A",
                "program_family_id": "FAM_A",
                "program_family_label": "A",
                "institute": "Inst A",
                "career_track": "leadership",
                "score": 80.0,
                "level_rank_gap": 1,
            },
            {
                "program_code": "P_C",
                "program_name": "C",
                "program_family_id": "FAM_C",
                "program_family_label": "C",
                "institute": "Inst C",
                "career_track": "leadership",
                "score": 79.0,
                "level_rank_gap": 0,
            },
            {
                "program_code": "P_LOW",
                "program_name": "Low",
                "program_family_id": "FAM_LOW",
                "program_family_label": "Low",
                "institute": "Inst L",
                "career_track": "business_strategy",
                "score": 35.0,  # below threshold 40
                "level_rank_gap": 0,
            },
        ]
        near_ties_log = []
        ranked = rerank_candidates(
            synthetic,
            top_k=3,
            min_score_threshold=40.0,
            max_same_track=2,
            tie_margin=2.0,
            near_ties_out=near_ties_log,
        )
        # P_LOW dropped (<40). P_B (80.0), P_A (80.0), P_C (79.0) are all within tie_margin=2.0!
        # Deterministic tiebreak: lower level_rank_gap first (P_C gap=0), then program_code asc (P_A gap=1 before P_B gap=1).
        # max_same_track=2 keeps [P_C, P_A].
        self.assertEqual([r["program_code"] for r in ranked], ["P_C", "P_A"])
        self.assertGreaterEqual(len(near_ties_log), 1)
        self.assertEqual(near_ties_log[0]["event"], "near_tie")
        self.assertIn("first_score", near_ties_log[0])
        self.assertIn("second_score", near_ties_log[0])

    def test_known_ineligible_students_return_no_strong_match(self) -> None:
        for sid in ("STU041", "STU045", "STU047", "STU048"):
            row = self.students_df[self.students_df["student_id"] == sid].iloc[0]
            res = self.recommender.evaluate_student_recommendations(row)
            self.assertTrue(res["no_strong_match"], f"{sid} expected no_strong_match")
            self.assertEqual(len(res["recommendations"]), 0)

    def test_stu025_cdaio_blocks_genai_by_downgrade_gate(self) -> None:
        stu025 = self.students_df[self.students_df["student_id"] == "STU025"].iloc[0]
        res = self.recommender.evaluate_student_recommendations(stu025)
        self.assertIn("IIMV-EAGL", res["gate_removals"])
        self.assertTrue(
            any(f["gate"] == "same_function_downgrade" for f in res["gate_removals"]["IIMV-EAGL"])
        )

    # ------------------------------------------------------------------
    # 5. Template reasons & PII-free audit logging
    # ------------------------------------------------------------------
    def test_template_reasons_and_pii_free_logging(self) -> None:
        student = self.students_df[self.students_df["student_id"] == "STU014"].iloc[0].copy()
        student["email"] = "secret.hr.director@company.com"

        with tempfile.TemporaryDirectory() as tmpdir:
            log_file = Path(tmpdir) / "audit.jsonl"
            res = rank_candidate_programs(
                student_record=student,
                programs_df=self.programs_df,
                enable_logging=True,
                log_path=log_file,
            )
            self.assertTrue(log_file.exists())
            raw_log = log_file.read_text(encoding="utf-8")
            # Plaintext email MUST NOT appear anywhere in logs
            self.assertNotIn("secret.hr.director@company.com", raw_log)

            entry = json.loads(raw_log.strip())
            self.assertEqual(entry["student_id"], "STU014")
            self.assertIn("timestamp_utc", entry)
            self.assertIn("config_versions", entry)
            self.assertIn("derived_fields", entry)
            self.assertIn("eligible_programs", entry)
            self.assertIn("top_3_shown", entry)
            self.assertIn("gate_removals", entry)

            # Verify template reasons format
            reasons = res["recommendations"][0]["reasons"]
            self.assertTrue(any("Moves from " in r for r in reasons))
            self.assertTrue(any("Student seniority is " in r for r in reasons))
            self.assertTrue(any("skills are new." in r for r in reasons))

    # ------------------------------------------------------------------
    # 6. Catalogue validation fails loudly on bad values
    # ------------------------------------------------------------------
    def test_catalog_validation_fails_loudly_on_invalid_values(self) -> None:
        # Invalid career_track
        bad_track = self.programs_df.copy()
        bad_track.loc[0, "career_track"] = "invalid_track"
        with self.assertRaises(ValueError):
            validate_programs_catalog(bad_track, raise_on_error=True, emit_warnings=False)

        # Invalid target_function
        bad_fn = self.programs_df.copy()
        bad_fn.loc[0, "target_function"] = "marketing"
        with self.assertRaises(ValueError):
            validate_programs_catalog(bad_fn, raise_on_error=True, emit_warnings=False)

        # Out-of-range level_rank
        bad_lvl = self.programs_df.copy()
        bad_lvl.loc[0, "level_rank"] = 6
        with self.assertRaises(ValueError):
            validate_programs_catalog(bad_lvl, raise_on_error=True, emit_warnings=False)

        # Multiple level_rank values within same program_family_id emits a data-quality warning (non-fatal)
        bad_fam = self.programs_df.copy()
        fam_idxs = bad_fam[bad_fam["program_family_id"] == "FAM_CHRO"].index
        self.assertGreaterEqual(len(fam_idxs), 2)
        bad_fam.loc[fam_idxs[0], "level_rank"] = 3
        fam_res = validate_programs_catalog(bad_fam, raise_on_error=True, emit_warnings=False)
        self.assertTrue(fam_res["is_valid"])
        self.assertTrue(any("FAM_CHRO" in w and "level_rank" in w for w in fam_res["warnings"]))

    # ------------------------------------------------------------------
    # 7. Regression tests for audit fixes (CXO, IT, degrees, tools, blank skills, level gap)
    # ------------------------------------------------------------------
    def test_audit_fixes_unseen_titles_degrees_and_tool_filtering(self) -> None:
        from src.data_loader import parse_normalized_skills
        from src.recommender import _score_industry_match, score_complement_and_novelty, score_level_step

        # General 'Chief ... Officer' -> seniority 5 (high), not 4 (low)
        for title in ("Chief Marketing Officer", "Chief Strategy Officer", "Chief Business Officer", "Chief Risk Officer"):
            lvl, title_lvl, _, conf = derive_student_seniority_details(title, 18.0)
            self.assertEqual((lvl, title_lvl, conf), (5, 5, "high"), f"Failed for {title}")

        # Standalone 'IT' -> technology (not unknown / general_mgmt)
        self.assertEqual(derive_student_function("IT Manager"), "technology")
        self.assertEqual(derive_student_function("Head of IT"), "technology")
        self.assertEqual(derive_student_function("Assistant Vice President - IT"), "technology")
        self.assertEqual(derive_student_function("VP - Sales & Marketing"), "general_mgmt")

        # Additional degree ordinals
        self.assertEqual(parse_qualification_ordinal("MS"), 3)
        self.assertEqual(parse_qualification_ordinal("M.S."), 3)
        self.assertEqual(parse_qualification_ordinal("CPA"), 3)
        self.assertEqual(parse_qualification_ordinal("ICWA"), 3)
        self.assertEqual(parse_qualification_ordinal("BS"), 2)

        # Unprefixed tool items dropped from skills_covered (GAL-C1, PCAIL)
        gal_skills = parse_normalized_skills(self._program_row("GAL-C1")["skills_covered"])
        self.assertNotIn("chatgpt", gal_skills)
        self.assertNotIn("claude", gal_skills)
        self.assertNotIn("airtable", gal_skills)

        # Blank skills_covered (IIM-TRICHY-CTO) gets conservative default overlap (not 0.0 bonus)
        stu_prof = extract_student_profile(
            self.students_df[self.students_df["student_id"] == "STU003"].iloc[0],
            self.programs_df,
            self.configs,
        )
        _, comp_meta = score_complement_and_novelty(
            stu_prof, self._program_row("IIM-TRICHY-CTO"), self.configs
        )
        self.assertGreater(comp_meta["token_overlap_ratio"], 0.0)

        # level_rank_gap capped at min(5, highest_completed_level + 1) = 5 when completed_level == 5
        stu_lvl5 = extract_student_profile(
            self.students_df[self.students_df["student_id"] == "STU024"].iloc[0],
            self.programs_df,
            self.configs,
        )
        _, lvl_meta = score_level_step(stu_lvl5, self._program_row("IIMR PGCEO"), self.configs)
        self.assertEqual(lvl_meta["level_rank_gap"], 0)

        # Cross-industry (...) matches listed industry (1.0) and stays neutral (0.5) for unlisted
        params = self.configs["weights"]["goal_and_industry_params"]
        sc_match, st_match = _score_industry_match(
            "Manufacturing",
            "Cross-industry (Manufacturing; Logistics & Supply Chain)",
            params,
        )
        self.assertEqual((sc_match, st_match), (1.0, "matched"))
        sc_neut, st_neut = _score_industry_match(
            "BFSI",
            "Cross-industry (Manufacturing; Logistics & Supply Chain)",
            params,
        )
        self.assertEqual((sc_neut, st_neut), (0.5, "neutral"))


if __name__ == "__main__":
    unittest.main()
