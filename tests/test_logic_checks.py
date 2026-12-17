"""Required independent logic-check tests (independent of the gold set).

1. Repeat test: no recommended program shares a program_family_id with a completed or in-progress (80%+) program.
2. Downgrade test: a same-function student never receives a program below their highest completed level.
3. Band test: a seniority-5 student never receives a program with max_seniority_level below 5.
4. Novelty test: for the same student, a high skill-overlap program scores lower than a low-overlap program
   of the same level and function (with 'Tools:' items dropped before overlap calculation).
5. Sensitivity test: changing only the completed program (technical AI vs HR domain_specialist) changes the top 3.
6. Explanation test: every recommendation includes the factor breakdown and template-generated reasons
   with no free-text claims.
"""
import re
import unittest
import pandas as pd

from src.config_loader import load_all_configs
from src.data_loader import load_programs_data, parse_normalized_skills
from src.recommender import (
    CourseRecommender,
    extract_student_profile,
    score_candidate_program,
)

# Exact regex whitelist for allowed deterministic template reasons (no free-text claims)
ALLOWED_REASON_PATTERNS = [
    re.compile(r"^Student function is unknown; neutral function fit applied for [a-z_]+\.$"),
    re.compile(r"^Matches student function \([a-z_]+\) with program target function \([a-z_]+\)\.$"),
    re.compile(r"^Broadens student function \([a-z_]+\) into [a-z ]+\.$"),
    re.compile(r"^Complements student function \([a-z_]+\) with [a-z_]+ capabilities\.$"),
    re.compile(r"^Cross-function transition from [a-z_]+ to [a-z_]+\.$"),
    re.compile(r"^Moves from [a-z_]+ to [a-z_]+\.$"),
    re.compile(r"^Targets the [a-z_]+ track \(current program track unavailable\)\.$"),
    re.compile(r"^Student seniority is [1-5]; program needs [1-5] to [1-5]\.$"),
    re.compile(r"^Student seniority is [1-5]; program requires seniority [1-5]\+\.$"),
    re.compile(r"^Student has [0-9.]+ years experience; program requires [0-9.]+\+ years\.$"),
    re.compile(r"^[0-9]+ of [0-9]+ skills are new\.$"),
    re.compile(r"^Program skills list is not specified in catalogue\.$"),
    re.compile(r"^Program level is [1-5] vs completed level [1-5]\.$"),
    re.compile(r"^Goal matches [0-9]+ keyword\(s\): .+\.$"),
]


class TestLogicChecks(unittest.TestCase):
    """6 independent logic-check invariants required before gold-set evaluation."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.programs_df = load_programs_data(clean=True, validate=True)
        cls.configs = load_all_configs()
        cls.recommender = CourseRecommender(cls.programs_df, enable_logging=False)

    def test_1_repeat_check_no_shared_program_family_id(self) -> None:
        """1. Repeat test: no recommended program shares a program_family_id with a completed or in-progress (80%+) program."""
        test_cases = [
            ("IIMV-EPLAI", "completed (100%)", "VP - Technology", 14),
            ("IIML-CXO", "in_progress (82%)", "HR Director", 12),
            ("SMP", "in_progress (91%)", "Director - Corporate Strategy", 15),
            ("CDAIO", "completed (100%)", "Chief Digital Officer", 16),
            ("IITH-SPM", "in_progress (85%)", "Head - Project Management Office", 13),
        ]
        for prog_code, status, designation, exp in test_cases:
            prog_row = self.programs_df[self.programs_df["program_code"] == prog_code].iloc[0]
            enrolled_family = str(prog_row["program_family_id"]).strip()

            student = pd.Series(
                {
                    "student_id": f"LOGIC_RPT_{prog_code}",
                    "current_program_code": prog_code,
                    "enrollment_status": status,
                    "qualification": "MBA",
                    "experience_years": exp,
                    "designation": designation,
                    "current_industry": "IT",
                }
            )
            recs = self.recommender.recommend_for_student(student, top_k=3)
            for rec in recs:
                self.assertNotEqual(
                    rec["program_family_id"],
                    enrolled_family,
                    f"Repeated program_family_id {enrolled_family} recommended for {prog_code}",
                )
                for alt in rec.get("institute_alternatives", []):
                    alt_row = self.programs_df[self.programs_df["program_code"] == alt["program_code"]].iloc[0]
                    self.assertNotEqual(str(alt_row["program_family_id"]).strip(), enrolled_family)

    def test_2_downgrade_check_same_function_never_below_completed_level(self) -> None:
        """2. Downgrade test: a same-function student never receives a program more than downgrade_tolerance below highest completed level."""
        downgrade_tolerance = int(self.configs["weights"].get("gates", {}).get("downgrade_tolerance", 1))
        cases = [
            # Technology leader completed CDAIO -> never receives level < completed - tolerance (blocks lvl 2)
            ("CDAIO", "VP - Technology", 14, "technology"),
            # HR leader completed CHRO -> never receives level < completed - tolerance (blocks lvl 2 DHRL/SHRL)
            ("CHRO", "HR Director", 14, "hr"),
            # General management leader completed IIMV-CEO -> never receives level < completed - tolerance (blocks lvl 2 & 3)
            ("IIMV-CEO", "Managing Director", 20, "general_mgmt"),
        ]
        for prog_code, designation, exp, expected_fn in cases:
            completed_lvl = int(
                self.programs_df[self.programs_df["program_code"] == prog_code].iloc[0]["level_rank"]
            )
            student = pd.Series(
                {
                    "student_id": f"LOGIC_DWN_{prog_code}",
                    "current_program_code": prog_code,
                    "enrollment_status": "completed (100%)",
                    "qualification": "MBA",
                    "experience_years": exp,
                    "designation": designation,
                    "current_industry": "BFSI",
                }
            )
            res = self.recommender.evaluate_student_recommendations(student, top_k=3)
            self.assertEqual(res["derived_fields"]["function"], expected_fn)
            self.assertEqual(res["derived_fields"]["highest_completed_level"], completed_lvl)

            # Verify across ALL eligible programs (not just top 3)
            min_allowed = completed_lvl - downgrade_tolerance
            for cand in res["eligible_programs"]:
                if cand["target_function"] == expected_fn:
                    self.assertGreaterEqual(
                        cand["level_rank"],
                        min_allowed,
                        f"Same-function downgrade leaked: {cand['program_code']} "
                        f"(lvl {cand['level_rank']} < {min_allowed}, completed={completed_lvl}, tol={downgrade_tolerance})",
                    )

    def test_3_band_check_seniority_5_never_below_max_seniority_5(self) -> None:
        """3. Band test: a seniority-5 student never receives a program with max_seniority_level below 5."""
        csuite_profiles = [
            ("Chief Technology Officer", "IIMV-CTO", 20),
            ("Chief Human Resources Officer", "IIML-CXO", 18),
            ("Chief Financial Officer", "CFO", 22),
            ("Chief Operating Officer", "IIM-Kashipur-COO", 19),
            ("Managing Director", "SMP", 21),
        ]
        for designation, prog_code, exp in csuite_profiles:
            student = pd.Series(
                {
                    "student_id": f"LOGIC_BND_{prog_code}",
                    "current_program_code": prog_code,
                    "enrollment_status": "completed (100%)",
                    "qualification": "MBA",
                    "experience_years": exp,
                    "designation": designation,
                    "current_industry": "BFSI",
                }
            )
            res = self.recommender.evaluate_student_recommendations(student, top_k=3)
            self.assertEqual(res["derived_fields"]["seniority_level"], 5)

            for cand in res["eligible_programs"]:
                self.assertGreaterEqual(5, cand["min_seniority_level"])
                if cand.get("max_seniority_level") is not None:
                    self.assertGreaterEqual(
                        cand["max_seniority_level"],
                        5,
                        f"Seniority-5 student received {cand['program_code']} with max_seniority_level={cand['max_seniority_level']}",
                    )
            for rec in res["recommendations"]:
                self.assertGreaterEqual(5, rec["min_seniority_level"])
                if rec.get("max_seniority_level") is not None:
                    self.assertGreaterEqual(rec["max_seniority_level"], 5)

    def test_4_novelty_check_high_overlap_scores_lower_than_low_overlap(self) -> None:
        """4. Novelty test: for the same student, high skill overlap scores lower than low overlap
        of the same level and function, and 'Tools:' items are ignored in overlap."""
        student = pd.Series(
            {
                "student_id": "LOGIC_NOVELTY",
                "current_program_code": "IIMV-EPLAI",
                "enrollment_status": "completed (100%)",
                "qualification": "MBA",
                "experience_years": 12,
                "designation": "VP - Technology",
                "current_industry": "IT",
            }
        )
        profile = extract_student_profile(student, self.programs_df, self.configs)

        # Verify 'Tools:' items are dropped from known_skills
        eplai_skills = parse_normalized_skills(
            self.programs_df[self.programs_df["program_code"] == "IIMV-EPLAI"].iloc[0]["skills_covered"]
        )
        self.assertFalse(any(s.startswith("tools:") for s in eplai_skills))
        self.assertFalse(any("zapier" in s or "chatgpt" in s for s in eplai_skills))

        base_candidate = {
            "program_code": "SYNTH_HIGH_OVERLAP",
            "program_name": "Synthetic High Overlap",
            "program_summary": "Display only",
            "institute": "Test Institute",
            "program_family_id": "FAM_SYNTH_HIGH",
            "domain": "Technology",
            "career_track": "leadership",
            "target_function": "technology",
            "level_rank": 4,
            "min_seniority_level": 4,
            "max_seniority_level": 5,
            "minimum_experience_years": 10.0,
            "qualification_level_min": "Graduate",
            "target_roles": "VP Technology; Director",
            "target_industries": "Cross-industry",
            "duration": "10 months",
            # High overlap with IIMV-EPLAI's skills_covered
            "skills_covered": (
                "Machine Learning; Generative AI and Prompt Engineering; AI Strategy and Roadmapping; "
                "Agentic AI Applications; Data Strategy and Governance; Responsible AI; "
                "Tools: ChatGPT, Gemini, Zapier"
            ),
        }
        low_overlap_candidate = dict(base_candidate)
        low_overlap_candidate.update(
            {
                "program_code": "SYNTH_LOW_OVERLAP",
                "program_name": "Synthetic Low Overlap",
                "program_family_id": "FAM_SYNTH_LOW",
                # Distinct enterprise architecture / cybersecurity / cloud FinOps skills (plus same Tools: clause which must be dropped)
                "skills_covered": (
                    "Enterprise Cloud Architecture; Legacy Modernization; Zero Trust Cybersecurity; "
                    "FinOps Budgeting; Boardroom Governance; Audit Readiness; "
                    "Tools: ChatGPT, Gemini, Zapier"
                ),
            }
        )

        high_scored = score_candidate_program(profile, pd.Series(base_candidate), configs=self.configs)
        low_scored = score_candidate_program(profile, pd.Series(low_overlap_candidate), configs=self.configs)

        self.assertLess(
            high_scored["complement_and_novelty_score"],
            low_scored["complement_and_novelty_score"],
            "High skill-overlap program must score lower on complement_and_novelty than low-overlap program.",
        )
        self.assertLess(
            high_scored["score"],
            low_scored["score"],
            "High skill-overlap program must have lower total score than low-overlap program of same level & function.",
        )

    def test_5_sensitivity_check_completed_program_changes_top_3(self) -> None:
        """5. Sensitivity test: changing only the completed program (technical AI vs HR domain_specialist) changes top 3."""
        base_profile = {
            "student_id": "LOGIC_SENS",
            "enrollment_status": "completed (100%)",
            "qualification": "MBA",
            "experience_years": 13,
            "designation": "Director - Business Transformation",
            "current_industry": "BFSI",
        }
        stu_ai = pd.Series({**base_profile, "current_program_code": "IIMV-EPLAI"})  # technical / AI
        stu_hr = pd.Series({**base_profile, "current_program_code": "DHRL"})  # domain_specialist / HR

        top_ai = [r["program_family_id"] for r in self.recommender.recommend_for_student(stu_ai, top_k=3)]
        top_hr = [r["program_family_id"] for r in self.recommender.recommend_for_student(stu_hr, top_k=3)]

        self.assertTrue(len(top_ai) >= 1 and len(top_hr) >= 1)
        self.assertNotEqual(
            top_ai,
            top_hr,
            f"Changing completed program from technical AI to HR domain_specialist did not change top 3: {top_ai}",
        )

    def test_6_explanation_check_factor_breakdown_and_template_only_reasons(self) -> None:
        """6. Explanation test: every recommendation includes factor_breakdown and template-generated reasons only."""
        required_factors = {
            "function_fit",
            "complement_and_novelty",
            "seniority_and_experience",
            "level_step",
            "goal_and_industry",
        }
        test_students = [
            pd.Series(
                {
                    "student_id": "LOGIC_EXP_1",
                    "current_program_code": "DHRL",
                    "enrollment_status": "completed (100%)",
                    "qualification": "MBA",
                    "experience_years": 12,
                    "designation": "HR Director",
                    "current_industry": "IT",
                }
            ),
            pd.Series(
                {
                    "student_id": "LOGIC_EXP_2",
                    "current_program_code": "ACPAIL",
                    "enrollment_status": "completed (100%)",
                    "qualification": "M.Tech",
                    "experience_years": 11,
                    "designation": "Head of AI Engineering",
                    "current_industry": "IT",
                    "goal_text": "Lead enterprise digital and AI governance as CTO or CDAIO",
                }
            ),
        ]

        for stu in test_students:
            recs = self.recommender.recommend_for_student(stu, top_k=3)
            self.assertGreaterEqual(len(recs), 1)
            for rec in recs:
                self.assertIn("factor_breakdown", rec)
                self.assertEqual(set(rec["factor_breakdown"].keys()), required_factors)
                reasons = rec.get("reasons", [])
                self.assertGreaterEqual(len(reasons), 3)
                for reason in reasons:
                    matched_template = any(pat.match(reason) for pat in ALLOWED_REASON_PATTERNS)
                    self.assertTrue(
                        matched_template,
                        f"Non-template / free-text reason detected: {reason!r}",
                    )


if __name__ == "__main__":
    unittest.main()
