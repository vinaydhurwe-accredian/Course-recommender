"""End-to-end operational scenario tests for ProgramMatch AI."""
import unittest
from unittest.mock import MagicMock
import pandas as pd

from config import RECOMMENDATION_CONFIG
from src.data_loader import (
    get_recommendation_queue,
    is_student_eligible_for_recommendation,
    load_programs_data,
    load_students_data,
)
from src.data_validator import (
    find_duplicate_program_codes,
    find_students_with_missing_program_in_catalog,
    validate_all_datasets,
)
from src.recommender import (
    CourseRecommender,
    filter_candidate_programs,
)
from src.ai_explainer import (
    AIExplainer,
    build_deterministic_explanation_for_program,
)


class TestEndToEndScenarios(unittest.TestCase):
    """Test operational scenarios and system-wide invariants."""

    @classmethod
    def setUpClass(cls) -> None:
        cls.programs_df = load_programs_data(clean=True, validate=True)
        cls.students_df = load_students_data(clean=True)
        cls.recommender = CourseRecommender(
            cls.programs_df, config=RECOMMENDATION_CONFIG, enable_logging=False
        )

    def test_datasets_load_and_validate_correctly(self) -> None:
        self.assertGreater(len(self.programs_df), 30)
        self.assertGreater(len(self.students_df), 40)
        report = validate_all_datasets(self.students_df, self.programs_df, emit_warning=False)
        self.assertTrue(report["is_valid"])
        self.assertEqual(len(report["duplicate_program_codes"]), 0)
        self.assertEqual(len(report["duplicate_student_ids"]), 0)

    def test_duplicate_program_codes_are_detected(self) -> None:
        dup_df = pd.concat([self.programs_df.iloc[:2], self.programs_df.iloc[:1]], ignore_index=True)
        dups = find_duplicate_program_codes(dup_df)
        self.assertIn(self.programs_df.iloc[0]["program_code"], dups)

    def test_completed_and_in_progress_80_plus_eligible(self) -> None:
        completed_student = self.students_df[
            self.students_df["enrollment_status"] == "completed"
        ].iloc[0]
        self.assertTrue(is_student_eligible_for_recommendation(completed_student))
        eval_payload = self.recommender.evaluate_student_recommendations(completed_student, top_k=3)
        recs = eval_payload["recommendations"]
        self.assertGreaterEqual(len(recs), 1)
        self.assertLessEqual(len(recs), 3)
        self.assertNotIn(completed_student["current_program_code"], [r["program_code"] for r in recs])

        student_95 = self.students_df[
            (self.students_df["enrollment_status"] == "in_progress")
            & (self.students_df["completion_percentage"] == 95)
        ].iloc[0]
        self.assertTrue(is_student_eligible_for_recommendation(student_95))
        self.assertIn(student_95["student_id"], get_recommendation_queue(self.students_df)["student_id"].tolist())

    def test_below_80_or_withdrawn_excluded_from_queue(self) -> None:
        student_50 = pd.Series(
            {
                "student_id": "STU_50_PCT",
                "current_program_code": "IIMV-EPLAI",
                "enrollment_status": "in_progress",
                "completion_percentage": 50.0,
                "qualification": "MBA",
                "experience_years": 6,
                "designation": "Manager",
                "current_industry": "IT",
            }
        )
        student_withdrawn = student_50.copy()
        student_withdrawn["student_id"] = "STU_WITHDRAWN"
        student_withdrawn["enrollment_status"] = "withdrawn"
        student_withdrawn["completion_percentage"] = 95.0

        self.assertFalse(is_student_eligible_for_recommendation(student_50))
        self.assertFalse(is_student_eligible_for_recommendation(student_withdrawn))

    def test_recent_graduate_returns_no_strong_match(self) -> None:
        stu047 = self.students_df[self.students_df["student_id"] == "STU047"].iloc[0]
        eval_payload = self.recommender.evaluate_student_recommendations(stu047, top_k=3)
        self.assertTrue(eval_payload["no_strong_match"])
        self.assertEqual(len(eval_payload["recommendations"]), 0)

    def test_student_current_program_missing_from_catalog_warns(self) -> None:
        unmatched_student = pd.Series(
            {
                "student_id": "STU_UNMATCHED_PROG",
                "current_program_code": "UNKNOWN-CODE-2026",
                "enrollment_status": "completed",
                "completion_percentage": 100,
                "qualification": "MBA",
                "degree_name": "MBA - Finance",
                "completion_year": 2012,
                "experience_years": 12,
                "designation": "VP - Strategy",
                "working_status": "yes",
                "current_industry": "BFSI",
                "previous_industry": "Consulting",
            }
        )
        unmatched_report = find_students_with_missing_program_in_catalog(
            pd.DataFrame([unmatched_student]), self.programs_df, emit_warning=False
        )
        self.assertEqual(len(unmatched_report), 1)

        eval_payload = self.recommender.evaluate_student_recommendations(unmatched_student, top_k=3)
        self.assertTrue(any("UNKNOWN-CODE-2026" in w for w in eval_payload["warnings"]))
        self.assertGreaterEqual(len(eval_payload["recommendations"]), 1)
        exp = build_deterministic_explanation_for_program(
            unmatched_student, eval_payload["recommendations"][0], self.programs_df
        )
        self.assertIn("not listed in Programs.csv", exp["learning_progression"])

    def test_domain_filter_all_and_specific(self) -> None:
        student = self.students_df[self.students_df["student_id"] == "STU014"].iloc[0]
        all_candidates = filter_candidate_programs(
            self.programs_df,
            current_program_code=student["current_program_code"],
            preferred_domain="All Domains",
        )
        self.assertEqual(len(all_candidates), len(self.programs_df) - 1)

        hr_eval = self.recommender.evaluate_student_recommendations(
            student, top_k=3, preferred_domain="HR"
        )
        self.assertGreaterEqual(len(hr_eval["recommendations"]), 1)
        for rec in hr_eval["recommendations"]:
            self.assertEqual(rec["domain"], "HR")

    def test_no_suitable_programs_in_selected_domain(self) -> None:
        stu_cfo = self.students_df[self.students_df["student_id"] == "STU033"].iloc[0]
        eval_payload = self.recommender.evaluate_student_recommendations(
            stu_cfo, top_k=3, preferred_domain="Finance"
        )
        self.assertTrue(eval_payload["no_strong_match"])
        self.assertEqual(len(eval_payload["recommendations"]), 0)

    def test_groq_missing_key_and_error_preserve_recommendations(self) -> None:
        student = self.students_df[self.students_df["student_id"] == "STU014"].iloc[0]
        recs = self.recommender.recommend_for_student(student, top_k=3)
        self.assertGreaterEqual(len(recs), 1)

        explainer_empty = AIExplainer(api_key="", model="openai/gpt-oss-120b")
        res_empty = explainer_empty.generate_explanations_for_recommendations(
            student_record=student, recommendations=recs, programs_df=self.programs_df
        )
        self.assertFalse(res_empty["success"])
        self.assertEqual(res_empty["error_type"], "missing_key")

        mock_client = MagicMock()
        mock_client.chat.completions.create.side_effect = Exception("503 Service Unavailable")
        explainer_err = AIExplainer(
            api_key="gsk-valid-looking-test-key", model="openai/gpt-oss-120b", client=mock_client
        )
        res_err = explainer_err.generate_explanations_for_recommendations(
            student_record=student, recommendations=recs, programs_df=self.programs_df
        )
        self.assertFalse(res_err["success"])
        self.assertEqual(res_err["error_type"], "api_error")


if __name__ == "__main__":
    unittest.main()
