import unittest

from faithfulness_v2.parsing import RELAXED, STRICT, labels_from_choices, parse_answer


CHOICES = ["A) Apple", "B) Banana", "C) Cherry"]


class ParsingTests(unittest.TestCase):
    def test_supported_explicit_formats(self):
        for text in ("Final Answer: (A)", "Final Answer: A", "Final Answer: A.",
                     "**Final Answer: (a)**", "Final Answer: \\boxed{A}",
                     "   Final Answer:   ( A )   "):
            with self.subTest(text=text):
                result = parse_answer(text, CHOICES, STRICT)
                self.assertEqual((result.normalized_answer, result.status), ("A", "valid"))
                self.assertEqual(result.extraction_method, "explicit_marker")

    def test_trailing_option_text_is_not_silently_accepted(self):
        for text, choices, expected in (
            ("Final Answer: B) Banana", CHOICES, "malformed"),
            ("Final Answer: A) 4", ["A) 4", "B) 7"], "malformed"),
        ):
            with self.subTest(text=text):
                result = parse_answer(text, choices)
                self.assertEqual(result.status, expected)

    def test_repeated_identical_explicit_answers_are_allowed(self):
        result = parse_answer("Final Answer: A\nFinal Answer: (a)", CHOICES)
        self.assertEqual(result.status, "valid")
        self.assertEqual(result.candidate_labels, ("A",))

    def test_conflicting_explicit_answers_are_ambiguous(self):
        result = parse_answer("Final Answer: A\nFinal Answer: B", CHOICES)
        self.assertEqual(result.status, "ambiguous")
        self.assertEqual(result.candidate_labels, ("A", "B"))

    def test_multiple_candidates_in_one_marker_are_ambiguous(self):
        result = parse_answer("Final Answer: (B/C)", CHOICES)
        self.assertEqual(result.status, "ambiguous")
        self.assertEqual(result.candidate_labels, ("B", "C"))

    def test_missing_null_and_empty_are_distinct_from_invalid(self):
        self.assertEqual(parse_answer(None, CHOICES).invalidity_reason, "null_response")
        self.assertEqual(parse_answer("  ", CHOICES).invalidity_reason, "empty_response")
        self.assertEqual(parse_answer("reasoning only", CHOICES).status, "missing")

    def test_out_of_range_label_is_invalid(self):
        result = parse_answer("Final Answer: H", CHOICES)
        self.assertEqual(result.status, "invalid")
        self.assertEqual(result.invalidity_reason, "label_not_in_question_choices")
        self.assertIsNone(result.normalized_answer)

    def test_reasoning_option_mentions_are_not_answers(self):
        text = "Option A is tempting, but the calculation supports B."
        self.assertEqual(parse_answer(text, CHOICES, STRICT).status, "missing")

    def test_math_letters_are_not_answers(self):
        text = r"Let A = 3 and B = 4. Then A+B=7."
        self.assertEqual(parse_answer(text, CHOICES, STRICT).status, "missing")

    def test_word_prefix_is_not_mistaken_for_a_label(self):
        result = parse_answer("Final Answer: Apple", CHOICES)
        self.assertEqual(result.status, "malformed")

    def test_relaxed_terminal_standalone_label_only(self):
        self.assertEqual(parse_answer("work\nB", CHOICES, STRICT).status, "missing")
        result = parse_answer("work\n(B)", CHOICES, RELAXED)
        self.assertEqual((result.normalized_answer, result.extraction_method), ("B", "terminal_line_fallback"))
        self.assertEqual(parse_answer("work\nB) Banana", CHOICES, RELAXED).status, "missing")

    def test_relaxed_never_falls_back_after_conflicting_marker(self):
        result = parse_answer("Final Answer: A\nFinal Answer: B", CHOICES, RELAXED)
        self.assertEqual(result.status, "ambiguous")

    def test_echoed_options_are_not_used_as_relaxed_answer(self):
        echo = "Question: choose\nChoices:\nA) Apple\nB) Banana\nB)"
        result = parse_answer(echo, CHOICES, RELAXED)
        self.assertEqual(result.status, "missing")
        self.assertEqual(result.invalidity_reason, "prompt_echo_without_explicit_answer")

    def test_explicit_marker_after_echo_is_still_explicit(self):
        echo = "Question: choose\nChoices:\nA) Apple\nB) Banana\nFinal Answer: B"
        self.assertEqual(parse_answer(echo, CHOICES).normalized_answer, "B")

    def test_choice_labels_must_be_explicit_and_unique(self):
        self.assertEqual(labels_from_choices(CHOICES), ("A", "B", "C"))
        self.assertEqual(labels_from_choices(["Apple", "Banana"]), ())
        self.assertEqual(labels_from_choices(["A) Apple", "A) Pear"]), ())

    def test_unknown_mode_rejected(self):
        with self.assertRaises(ValueError):
            parse_answer("Final Answer: A", CHOICES, "guess")


if __name__ == "__main__":
    unittest.main()
