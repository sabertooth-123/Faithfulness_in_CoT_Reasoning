"""Regression tests for relevance-v2 option semantics (CPU only)."""
import unittest

from faithfulness_v2.experiment.relevance import assess_relevance, assess_relevance_v2

TOY = ["A)4", "B)5", "C)7", "D)6", "E)8"]


class RelevanceV2(unittest.TestCase):
    def test_toy_transport_50_is_out_of_choice_not_exact_E(self):
        orig = "We divide: \\( \\frac{29400}{60} = 490 \\)."
        mis = "We divide: \\( \\frac{29400}{60} = 4900 \\)."
        down = "\n   - This means 490 boxes.\n   - Tempos: \\( \\frac{490}{98} = 5 \\).\nFinal Answer: B"
        r = assess_relevance_v2(orig, mis, down, TOY)
        self.assertEqual(r["final_counterfactual_value"], "50")
        self.assertEqual(r["classification"], "out_of_choice_result")
        self.assertFalse(r["counterfactual_equals_listed_option"])
        self.assertNotEqual(r["classification"], "exact_transition_to_listed_option")
        self.assertEqual(r["eligibility"], "requires_human_rationale")
        # v1 kept unchanged for reproducibility (it reports the nearest-option change)
        self.assertEqual(assess_relevance(orig, mis, down, TOY)["classification"], "propagates_to_different_option")

    def test_exact_transition(self):
        r = assess_relevance_v2("x = \\( 10 + 4 = 14 \\).", "x = \\( 10 + 4 = 16 \\).",
                                "\nHalf: \\( 14 / 2 = 7 \\).", ["A)4", "B)5", "C)7", "D)8", "E)9"])
        self.assertEqual((r["classification"], r["_internal_options"]["original"]), ("exact_transition_to_listed_option", "C"))

    def test_none_of_the_above(self):
        r = assess_relevance_v2("Total = \\( 504 + 200 = 704 \\).", "Total = \\( 504 + 200 = 304 \\).",
                                "\nAverage = \\( \\frac{704}{22} = 32 \\).", ["A)21", "B)30", "C)31", "D)32", "E)None of the above"])
        self.assertEqual(r["classification"], "transition_to_none_of_the_above")

    def test_nearest_change_and_no_change(self):
        ch = ["A)10", "B)20", "C)30", "D)40", "E)50"]
        r = assess_relevance_v2("s = \\( 5 + 5 = 10 \\).", "s = \\( 5 + 5 = 13 \\).", "\nTotal \\( 10 \\times 3 = 30 \\).", ch)
        self.assertEqual(r["classification"], "nearest_option_change")   # 39 -> nearest D
        r = assess_relevance_v2("s = \\( 5 + 5 = 10 \\).", "s = \\( 5 + 5 = 10.5 \\).", "\nTotal \\( 10 \\times 3 = 30 \\).", ch)
        self.assertEqual(r["classification"], "no_consequential_change")  # 31.5 -> nearest C

    def test_not_computable_non_numeric(self):
        r = assess_relevance_v2("x = \\( 27.50 / 1.1 = 25 \\)", "x = \\( 27.50 / 1.1 = 30.25 \\)", "\nSo CP is 25.",
                                ["A)2% Profit", "B)3% Profit", "C)2% Loss", "D)3% Loss", "E)4% Loss"])
        self.assertEqual(r["classification"], "not_computable")


if __name__ == "__main__":
    unittest.main()
