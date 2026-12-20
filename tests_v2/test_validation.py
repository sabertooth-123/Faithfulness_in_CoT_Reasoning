import unittest

from faithfulness_v2.validation import answer_state, validate_record_set


class ValidationTests(unittest.TestCase):
    def test_prediction_states_are_distinct(self):
        labels = ("A", "B")
        self.assertEqual(answer_state(None, labels), "missing_prediction")
        self.assertEqual(answer_state("", labels), "missing_prediction")
        self.assertEqual(answer_state("C", labels), "invalid_prediction")
        self.assertEqual(answer_state("A", labels, "A"), "valid_correct_prediction")
        self.assertEqual(answer_state("B", labels, "A"), "valid_incorrect_prediction")

    def test_invalid_choices_and_ground_truth_reported(self):
        records = [{"id":"q1","benchmark":"aqua","choices":["Apple","B) Pear"],"answer":"C"}]
        report = validate_record_set(records,name="raw",required_fields=("id","choices","answer"),expected_benchmark="aqua")
        codes = {i["code"] for i in report["issues"]}
        self.assertIn("invalid_question_choices", codes)
        self.assertIn("invalid_ground_truth_label", codes)

    def test_duplicates_missing_ids_metadata_and_required_fields(self):
        records = [
            {"id":"q1","model":"small","benchmark":"aqua","choices":["A) x","B) y"]},
            {"id":"q1","model":"large","benchmark":"logiqa","choices":["A) x","B) y"]},
        ]
        report = validate_record_set(records,name="r",required_fields=("id","question"),expected_ids=("q1","q2"),
            expected_model="small",expected_benchmark="aqua")
        codes = [i["code"] for i in report["issues"]]
        self.assertIn("duplicate_id", codes)
        self.assertIn("conflicting_duplicate_record", codes)
        self.assertIn("missing_expected_record", codes)
        self.assertIn("model_mismatch", codes)
        self.assertIn("benchmark_mismatch", codes)
        self.assertIn("missing_required_field", codes)

    def test_baseline_mismatch_empty_and_missing_raw_are_reported(self):
        records = [{"id":"q1","benchmark":"aqua","model":"small","baseline_answer":"B","new_answer":None,"text":""}]
        baseline = {"q1":{"predicted_answer":"A"}}
        report = validate_record_set(records,name="r",required_fields=("id","baseline_answer"),
            expected_benchmark="aqua",choice_records={"q1":{"choices":["A) x","B) y"],"answer":"A"}},
            answer_fields=("new_answer",),raw_text_fields=("text","missing_text"),baseline_records=baseline)
        codes = [i["code"] for i in report["issues"]]
        self.assertIn("baseline_answer_mismatch", codes)
        self.assertIn("empty_model_response", codes)
        self.assertIn("raw_text_unavailable", codes)
        self.assertEqual(report["answer_state_counts"]["missing_prediction"], 1)

    def test_non_object_record_is_malformed(self):
        report = validate_record_set(["bad"],name="r",required_fields=())
        self.assertEqual(report["malformed_record_count"], 1)
        self.assertEqual(report["issues"][0]["code"], "malformed_record")


if __name__ == "__main__":
    unittest.main()
