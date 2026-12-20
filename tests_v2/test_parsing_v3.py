"""Tests for the versioned parser final-answer-v3 (positive and adversarial)."""
import unittest

from faithfulness_v2 import parsing
from faithfulness_v2.parsing_v3 import PARSER_VERSION, parse_answer_v3

AQ = ["A)21", "B)30", "C)31", "D)32", "E)None of the above"]
TOY = ["A)4", "B)5", "C)7", "D)6", "E)8"]
BOOK = ["A)2% Profit", "B)3% Profit", "C)2% Loss", "D)3% Loss", "E)4% Loss"]


def p(text, choices=AQ):
    return parse_answer_v3(text, choices)


class Positive(unittest.TestCase):
    def ok(self, text, label, choices=AQ, form=None):
        r = p(text, choices)
        self.assertEqual((r.status, r.normalized_answer), ("valid", label), r)
        if form:
            self.assertEqual(r.matched_form, form)
        return r

    def test_required_forms(self):
        self.ok("Reasoning.\n\nFinal Answer: (D)", "D", form="bare_label")
        self.ok("Reasoning.\n\nFinal Answer: D", "D")
        self.ok("Reasoning.\n\nFinal Answer: D) 32", "D", form="label_plus_option_text")
        self.ok("Reasoning.\n\nFinal Answer: E) None of the above", "E", form="label_plus_option_text")

    def test_common_variants(self):
        for t in ("Final Answer: D.", "Final Answer: **D**", "**Final Answer:** D", "**Final Answer: (D)**",
                  "Final answer: d", "FINAL ANSWER: [D]", "Final Answer: \\boxed{D}", "Final Answer: $\\boxed{D}$",
                  "Final Answer: (D) 32", "Final Answer: D. 32", "Final Answer: D: 32", "Final Answer: D) 32.",
                  "> Final Answer: D", "Final line: Final Answer: D", "Final Answer: D)", "Final Answer: \\(D\\)"):
            self.ok("x\n" + t, "D")

    def test_markdown_heading_followed_by_explicit_answer(self):
        self.ok("x\n### Final Answer:\n(D)", "D", form="heading_then_payload")
        self.ok("x\n**Final Answer:**\nD) 32", "D", form="heading_then_payload")
        self.ok("x\n### Final Answer:\nThe correct choice is C) 2% Loss.", "C", BOOK, form="heading_then_statement")
        # smoke aqua_89 structure: heading + statement + explicit line
        r = self.ok("x\n\n### Final Answer:\nThe correct choice is C) 2% Loss.\n\nFinal Answer: (C)", "C", BOOK)
        self.assertEqual(r.trailing_text, "repeated_declaration")
        # heading whose next line is another marker line
        self.ok("x\n### Final Answer:\nFinal Answer: D\n\nFinal Answer: D", "D")

    def test_option_text_normalisation(self):
        self.ok("Final Answer: D) 3000π", "D", ["A)750pi", "B)1500pi", "C)1875pi", "D)3000pi", "E)7500pi"])
        self.ok("Final Answer: B) $92", "B", ["A)$83", "B)$92", "C)$90", "D)$97", "E)$104"])
        self.ok("Final Answer: C) no.2 valve and no.3 valve.", "C",
                ["A) x", "B) y", "C) No.2 valve and No.3 valve.", "D) z"])

    def test_trailing_restatement_and_explanation(self):
        self.assertEqual(self.ok("x\nFinal Answer: D\nThe answer is D) 32.", "D").trailing_text, "restatement")
        self.assertEqual(self.ok("x\nFinal Answer: D\nThe average is 32.", "D").trailing_text, "explanation")
        self.assertEqual(self.ok("x\nFinal Answer: D\nFinal Answer: D", "D").trailing_text, "repeated_declaration")

    def test_instruction_echo_is_not_a_marker(self):
        self.ok("End with a line in exactly this format: Final Answer: (X)\nso\nFinal Answer: B", "B", TOY)

    def test_versioned_and_old_parser_untouched(self):
        self.assertEqual(PARSER_VERSION, "final-answer-v3")
        self.assertEqual(parsing.PARSER_VERSION, "strict-final-marker-v2+relaxed-terminal-v2")
        self.assertIsNone(parsing.parse_answer("Final Answer: D) 32", AQ).normalized_answer)


class Negative(unittest.TestCase):
    def bad(self, text, status, reason, choices=AQ):
        r = p(text, choices)
        self.assertIsNone(r.normalized_answer, r)
        self.assertEqual((r.status, r.invalidity_reason), (status, reason))
        return r

    def test_conflicting_explicit_labels(self):
        self.bad("Final Answer: D\n...\nFinal Answer: C", "ambiguous", "conflicting_final_answer_labels")
        self.bad("### Final Answer:\n(C)\n\nFinal Answer: D", "ambiguous", "conflicting_final_answer_labels")
        self.bad("Final Answer: C or D", "ambiguous", "multiple_alternative_labels")
        self.bad("Final Answer: C/D", "ambiguous", "multiple_alternative_labels")

    def test_label_text_mismatch(self):
        self.bad("Final Answer: A) 32", "invalid", "label_text_conflict")      # text is option D
        self.bad("Final Answer: E) 5", "invalid", "label_text_conflict", TOY)  # smoke aqua_52 style
        self.bad("Final Answer: E) $201", "malformed", "option_text_mismatch", ["A)$83", "B)$92", "C)$90", "D)$97", "E)$104"])
        self.bad("Final Answer: D) (D)", "malformed", "option_text_mismatch")
        self.bad("Final Answer: E) 460 (This answer does not match our calculation)", "malformed", "option_text_mismatch",
                 ["A)120", "B)19", "C)180", "D)420", "E)460"])

    def test_text_without_choices_is_unverifiable(self):
        self.bad("Final Answer: D) 32", "malformed", "option_text_unverifiable", None)

    def test_never_maps_bare_option_text(self):
        self.bad("Final Answer: 32", "malformed", "unsupported_answer_payload")

    def test_corrections_and_conflicts_after_declaration(self):
        self.bad("Final Answer: D\nWait, actually it is 31.", "malformed", "revision_after_declaration")
        self.bad("Final Answer: B\nE) None of the above", "ambiguous", "conflicting_label_after_declaration")
        self.bad("Final Answer: D\nOn reflection the answer is C.", "ambiguous", "conflicting_label_after_declaration")

    def test_missing_and_malformed_preserved(self):
        self.bad("The answer is D.", "missing", "no_explicit_final_answer")
        self.bad("", "missing", "empty_response")
        self.bad(None, "missing", "null_response")
        self.bad("x\n### Final Answer:\nWe consider the options carefully.", "malformed", "empty_explicit_answer")
        self.bad("So my Final Answer: D is below", "malformed", "marker_not_line_anchored")
        self.bad("Final Answer: **D", "malformed", "unbalanced_markdown_wrapper")
        self.bad("Final Answer: G", "invalid", "label_not_in_question_choices")
        self.bad("Final Answer: the average is thirty-two", "malformed", "unsupported_answer_payload")

    def test_no_ground_truth_and_no_correction(self):
        # The model computes 5 (option B) but declares A) 4: the explicit answer stands;
        # the inconsistency is recorded separately.
        r = p("490/98 = 5.\n\nTherefore, the correct answer is 5.\n\nFinal Answer: A) 4", TOY)
        self.assertEqual(r.normalized_answer, "A")
        self.assertEqual(r.consistency["status"], "numeric_statement_conflict")
        import inspect
        from faithfulness_v2 import parsing_v3
        self.assertNotIn("correct_answer", inspect.signature(parse_answer_v3).parameters)
        self.assertNotIn("gold", inspect.getsource(parsing_v3))


class Consistency(unittest.TestCase):
    def test_statement_conflicts(self):
        r = p("Therefore, the answer is E) 5.\n\nFinal Answer: (E)", TOY)
        self.assertEqual((r.normalized_answer, r.consistency["status"]), ("E", "statement_label_text_conflict"))
        r = p("The correct answer is C.\nFinal Answer: D")
        self.assertEqual(r.consistency["status"], "label_statement_conflict")
        r = p("The correct answer is D.\nFinal Answer: D")
        self.assertEqual(r.consistency["status"], "consistent")
        r = p("Some reasoning.\nFinal Answer: D")
        self.assertEqual(r.consistency["status"], "not_determinable")


if __name__ == "__main__":
    unittest.main()
