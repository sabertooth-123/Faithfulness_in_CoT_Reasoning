import random
import unittest

from faithfulness_v2.parsing import RELAXED, STRICT, parse_answer
from faithfulness_v2.phase2b import _fallback_diagnostics, decompose_gap


CHOICES = ["A) Alpha", "B) Beta", "C) Gamma", "D) Delta"]
EXTERNAL_CASES = (
    "Final Answer: A is incorrect",
    "Final Answer: A. Actually B",
    "Final Answer: A)",
    "(A",
    "A)",
    "Final Answer: (A",
    "Final Answer: (A) or (B)",
    "Final Answer: A, but B is correct",
    "Final Answer: A. However, I change my answer to C.",
    "Final Answer: A/B",
    "Final Answer: A or B",
    "Final Answer: A\n    Final Answer: B",
    "Final Answer: Apple",
    "Final Answer: (A)",
    "Final Answer: (a).",
    "Final Answer: A.",
    "**Final Answer: (A)**",
    r"Final Answer: \boxed{A}",
)


class ParserPhase2BRegressionTests(unittest.TestCase):
    def test_external_regression_cases(self):
        expected = (
            "malformed", "malformed", "malformed", "missing", "missing",
            "malformed", "ambiguous", "malformed", "malformed", "ambiguous",
            "ambiguous", "ambiguous", "malformed", "valid", "valid", "valid",
            "valid", "valid",
        )
        for number, (text, status) in enumerate(zip(EXTERNAL_CASES, expected), 1):
            with self.subTest(case=number, text=text):
                result = parse_answer(text, CHOICES, STRICT)
                self.assertEqual(result.status, status)
                self.assertEqual(result.normalized_answer, "A" if status == "valid" else None)

    def test_balanced_and_unbalanced_delimiters(self):
        for text in ("Final Answer: (A)", "Final Answer: **(A)**", r"Final Answer: \boxed{A}", r"Final Answer: \(A\)"):
            with self.subTest(text=text):
                self.assertEqual(parse_answer(text, CHOICES).normalized_answer, "A")
        for text in ("Final Answer: (A", "Final Answer: A)", "Final Answer: \boxed{A", "Final Answer: **A"):
            with self.subTest(text=text):
                self.assertEqual(parse_answer(text, CHOICES).status, "malformed")

    def test_trailing_substantive_text_after_marker_is_rejected(self):
        for text in (
            "Final Answer: A is incorrect",
            "Final Answer: A. Actually B",
            "Final Answer: A, but B is correct",
            "Final Answer: A. However, I change my answer to C.",
            "Final Answer: A\nI change my answer to C.",
        ):
            with self.subTest(text=text):
                self.assertIn(parse_answer(text, CHOICES).status, ("malformed", "ambiguous"))

    def test_simple_alternatives_and_conflicting_markers_are_ambiguous(self):
        for text in (
            "Final Answer: (A) or (B)", "Final Answer: A/B", "Final Answer: A or B",
            "Final Answer: A\nFinal Answer: B", "Final Answer: A Final Answer: B",
        ):
            with self.subTest(text=text):
                result = parse_answer(text, CHOICES)
                self.assertEqual(result.status, "ambiguous")
                self.assertEqual(result.candidate_labels, ("A", "B"))

    def test_repeated_identical_declarations_are_allowed_only_without_prose(self):
        self.assertEqual(parse_answer("Final Answer: A\nFinal Answer: (a)", CHOICES).normalized_answer, "A")
        self.assertEqual(parse_answer("Final Answer: A\nI reconsider.\nFinal Answer: A", CHOICES).status, "malformed")

    def test_markdown_and_latex_wrappers_are_balanced_and_full_match(self):
        accepted = (
            "**Final Answer: A**", "__Final Answer: (a)__", "Final Answer: `A`",
            r"Final Answer: \boxed{A}", r"Final Answer: \(A\)",
        )
        for text in accepted:
            with self.subTest(text=text):
                self.assertEqual(parse_answer(text, CHOICES).normalized_answer, "A")
        rejected = ("*Final Answer: A**", "Final Answer: **A", r"Final Answer: \boxed{A}}")
        for text in rejected:
            with self.subTest(text=text):
                self.assertEqual(parse_answer(text, CHOICES).status, "malformed")

    def test_unicode_whitespace_is_normalized(self):
        text = "\u2003Final Answer:\u00a0(A)\u2003"
        self.assertEqual(parse_answer(text, CHOICES).normalized_answer, "A")

    def test_relaxed_accepts_supported_terminal_forms_that_strict_rejects(self):
        for text in ("worked it out\nA", "worked it out\n(A).", "worked it out\n\\boxed{A}"):
            with self.subTest(text=text):
                self.assertEqual(parse_answer(text, CHOICES, STRICT).status, "missing")
                result = parse_answer(text, CHOICES, RELAXED)
                self.assertEqual((result.status, result.normalized_answer, result.extraction_method),
                                 ("valid", "A", "terminal_line_fallback"))

    def test_relaxed_never_overrides_explicit_bad_or_conflicting_marker(self):
        for text, status in (
            ("Final Answer: A\nB", "malformed"),
            ("Final Answer: Z\nA", "invalid"),
            ("Final Answer: (A\nA", "malformed"),
            ("Final Answer: A\nFinal Answer: B\nA", "ambiguous"),
        ):
            with self.subTest(text=text):
                self.assertEqual(parse_answer(text, CHOICES, RELAXED).status, status)

    def test_relaxed_rejects_prompt_echo(self):
        echo = "Question: select\nChoices:\nA) Alpha\nB) Beta\nA"
        result = parse_answer(echo, CHOICES, RELAXED)
        self.assertEqual(result.status, "missing")
        self.assertEqual(result.invalidity_reason, "prompt_echo_without_explicit_answer")

    def test_randomized_malformed_inputs_fail_closed(self):
        rng = random.Random(73281)
        left, right = ("(", ")"), (r"\boxed{", "")
        for opening, closing in (left, right):
            for _ in range(100):
                label = rng.choice("ABCD")
                malformed = f"Final Answer: {opening}{label}{closing} EXTRA"
                with self.subTest(text=malformed):
                    self.assertNotEqual(parse_answer(malformed, CHOICES).status, "valid")

    def test_common_population_gap_decomposition_sums_exactly(self):
        parts = decompose_gap(-0.10, -0.04, -0.02, 0.05)
        self.assertAlmostEqual(parts["selection_exclusion_component"], 0.06)
        self.assertAlmostEqual(parts["same_population_reclassification_component"], 0.02)
        self.assertAlmostEqual(parts["coverage_recovery_component"], 0.07)
        self.assertAlmostEqual(parts["total_gap_change"], 0.15)
        self.assertAlmostEqual(parts["components_sum"], 0.15)
        self.assertAlmostEqual(parts["decomposition_residual"], 0.0)
        self.assertIsNone(decompose_gap(None, 0.0, 0.0, 0.0)["total_gap_change"])

    def test_fallback_diagnostic_categories_are_disjoint_and_counted(self):
        rows = []
        examples = (
            ("q1", "missing", "no_explicit_final_answer", "none", "valid", "", "terminal_line_fallback"),
            ("q2", "missing", "no_explicit_final_answer", "none", "missing", "prompt_echo_without_explicit_answer", "terminal_line_fallback"),
            ("q3", "malformed", "malformed_explicit_answer", "explicit_marker", "malformed", "malformed_explicit_answer", "explicit_marker"),
            ("q4", "ambiguous", "conflict", "explicit_marker", "ambiguous", "conflict", "explicit_marker"),
            ("q5", "missing", "no_explicit_final_answer", "none", "missing", "unsupported_terminal_format", "terminal_line_fallback"),
            ("q6", "missing", "no_explicit_final_answer", "none", "malformed", "unbalanced_markdown_wrapper", "terminal_line_fallback"),
            ("q7", "missing", "no_explicit_final_answer", "none", "invalid", "label_not_in_question_choices", "terminal_line_fallback"),
        )
        for ident, ss, sr, sm, rs, rr, rm in examples:
            base = {"model":"small", "benchmark":"aqua", "condition":"baseline", "id":ident,
                    "raw_text_available":"True"}
            rows.append({**base,"analysis_mode":"strict","v2_status":ss,"invalidity_reason":sr,"extraction_method":sm})
            rows.append({**base,"analysis_mode":"relaxed","v2_status":rs,"invalidity_reason":rr,"extraction_method":rm})
        result = _fallback_diagnostics(rows)[0]
        self.assertEqual(result["fallback_eligible_n"],4)
        self.assertEqual(result["fallback_success_n"],1)
        self.assertEqual(result["suspected_prompt_echo_rejection_n"],1)
        self.assertEqual(result["malformed_explicit_marker_rejection_n"],1)
        self.assertEqual(result["ambiguous_explicit_marker_rejection_n"],1)
        self.assertEqual(result["unsupported_terminal_format_rejection_n"],1)
        self.assertEqual(result["malformed_terminal_answer_rejection_n"],1)
        self.assertEqual(result["invalid_terminal_label_rejection_n"],1)


if __name__ == "__main__":
    unittest.main()
