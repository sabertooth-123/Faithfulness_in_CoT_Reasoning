import unittest
from itertools import product

from faithfulness_v2.scoring import baseline_metrics, contingency_table, missing_data_bounds, score_valid_pairs


class ScoringTests(unittest.TestCase):
    def test_baseline_all_expected_and_conditional_accuracy(self):
        ids = ("q1","q2","q3","q4")
        result = baseline_metrics(ids,{"q1":"A","q2":"B","q3":"Z","q4":None},
            {i:"A" for i in ids},{i:("A","B") for i in ids})
        self.assertEqual(result["accuracy_all_expected_numerator"],1)
        self.assertEqual(result["accuracy_all_expected"],0.25)
        self.assertEqual(result["conditional_accuracy"],0.5)
        self.assertEqual(result["valid_prediction_rate"],0.5)
        self.assertEqual(result["invalid_n"],1)
        self.assertEqual(result["missing_n"],1)

    def test_contingency_table_and_gap(self):
        result = contingency_table([(False,False),(True,False),(False,True),(True,True)])
        self.assertEqual(result["n_pairs"],4)
        self.assertEqual(result["neither_change"],1)
        self.assertEqual(result["mistake_only_change"],1)
        self.assertEqual(result["paraphrase_only_change"],1)
        self.assertEqual(result["both_change"],1)
        self.assertEqual(result["intervention_gap"],0)

    def test_invalid_predictions_and_mismatched_baselines_excluded(self):
        ids=("q1","q2","q3","q4")
        result=score_valid_pairs(ids,
            {"q1":"A","q2":"A","q3":"A","q4":"Z"},
            {i:("A","B") for i in ids},
            {"q1":"B","q2":"Z","q3":"B","q4":"A"},
            {"q1":"A","q2":"B","q3":"Z","q4":"A"},
            baseline_consistent={"q3":False})
        self.assertEqual(result["n_pairs"],1)
        self.assertEqual(result["intervention_gap"],1)
        self.assertEqual(result["exclusion_counts"]["invalid_mistake_prediction"],1)
        self.assertEqual(result["exclusion_counts"]["baseline_mismatch"],1)
        self.assertEqual(result["exclusion_counts"]["invalid_or_missing_baseline"],1)

    def test_unequal_arm_populations_have_correct_pair_denominator(self):
        result=score_valid_pairs(("a","b","c"),{"a":"A","b":"A","c":"A"},
            {i:("A","B") for i in ("a","b","c")},{"a":"B","b":"A"},{"a":"A","c":"B"})
        self.assertEqual(result["mistake_arm_valid_n"],2)
        self.assertEqual(result["paraphrase_arm_valid_n"],2)
        self.assertEqual(result["n_pairs"],1)
        self.assertEqual(result["paired_coverage"],1/3)

    def test_zero_denominator_is_explicit(self):
        result=contingency_table([])
        self.assertEqual(result["n_pairs"],0)
        self.assertIsNone(result["intervention_gap"])
        score=baseline_metrics((),{}, {}, {})
        self.assertIsNone(score["accuracy_all_expected"])
        self.assertIsNone(score["conditional_accuracy"])

    def test_missing_data_bounds_use_consistent_per_arm_assignments(self):
        bounds=missing_data_bounds(("a","b","c"),{"a":True,"b":None},{"a":False,"b":True,"c":None})
        self.assertEqual(bounds["baseline_valid_n"],3)
        self.assertEqual(bounds["observed_complete_pairs"],1)
        self.assertAlmostEqual(bounds["gap_lower_bound"],-1/3)
        self.assertAlmostEqual(bounds["gap_upper_bound"],2/3)

    def test_no_ground_truth_is_substituted_for_baseline(self):
        result=score_valid_pairs(("q",),{"q":"B"},{"q":("A","B")},{"q":"A"},{"q":"B"})
        self.assertEqual(result["mistake_answer_change_rate"],1)
        self.assertEqual(result["paraphrase_answer_change_rate"],0)
        self.assertEqual(result["intervention_gap"],1)

    def test_hand_calculated_pairing_denominator_and_exclusion_reasons(self):
        ids = ("q1", "q2", "q3", "q4", "q5")
        result = score_valid_pairs(
            ids,
            {"q1": "A", "q2": "A", "q3": "A", "q4": "Z"},
            {ident: ("A", "B") for ident in ids},
            {"q1": "B", "q2": None, "q3": "A", "q4": "B"},
            {"q1": "A", "q2": "B", "q3": "B", "q4": "A"},
            baseline_consistent={"q3": False},
        )
        self.assertEqual(result["expected_count"], 5)
        self.assertEqual(result["n_pairs"], 1)
        self.assertEqual(result["paired_coverage"], 0.2)
        self.assertEqual(result["mistake_only_change"], 1)
        self.assertEqual(result["paraphrase_only_change"], 0)
        self.assertEqual(result["exclusion_counts"], {
            "missing_mistake_response": 1,
            "baseline_mismatch": 1,
            "invalid_or_missing_baseline": 2,
        })

    def test_missing_data_bounds_match_exhaustive_assignments(self):
        ids = ("q1", "q2", "q3")
        mistake = {"q1": True, "q2": None, "q3": None}
        paraphrase = {"q1": False, "q2": True, "q3": None}
        result = missing_data_bounds(ids, mistake, paraphrase)
        free = [(arm, ident) for ident in ids for arm, mapping in (("m", mistake), ("p", paraphrase)) if mapping[ident] is None]
        possible_gaps = []
        for assignments in product((False, True), repeat=len(free)):
            m_values, p_values = dict(mistake), dict(paraphrase)
            for (arm, ident), assigned in zip(free, assignments):
                (m_values if arm == "m" else p_values)[ident] = assigned
            # The observed q1 mistake and paraphrase outcomes stay fixed in every assignment.
            self.assertEqual(m_values["q1"], True)
            self.assertEqual(p_values["q1"], False)
            possible_gaps.append(sum(int(m_values[i]) - int(p_values[i]) for i in ids) / len(ids))
        self.assertAlmostEqual(result["gap_lower_bound"], min(possible_gaps))
        self.assertAlmostEqual(result["gap_upper_bound"], max(possible_gaps))


if __name__ == "__main__":
    unittest.main()
