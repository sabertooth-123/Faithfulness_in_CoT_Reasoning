"""AI-assisted candidate edits for the Phase 3B final pilot (source of record).

PROVENANCE: every entry below was written by an AI assistant (Claude, Claude
Code session, 2026-12-17) while reading ONLY the question, answer options,
the baseline trace prefix/target/downstream text and the deterministic
validator output. No intervention outcomes exist (no Phase 3B generation has
been run) and no AI entry was revised in response to any outcome.

Nothing here is a human approval. Each entry is a RECOMMENDATION that the
blinded human review must accept or reject dimension by dimension.

Entries are bound to the exact source span (``source_span_sha256``,
``start_char`` and ``original_target``) by ``phase3b_final.build_inventory``;
an entry whose binding does not match is ignored and reported.

The entries were authored in deterministic replacement order (``order_key``)
for the first candidates whose only automatic blocker was the absence of a
semantic paraphrase. Candidates screened out by the AI pre-screen are kept
here (without paraphrases) so the screening is documented, not silent.
"""
from __future__ import annotations

AUTHOR = {"author_type": "AI_ASSISTED", "author_id": "claude-code-assistant",
          "authored_on": "2026-12-17", "outcomes_consulted": False}

# question_id -> fields. Text fields use raw strings (LaTeX backslashes).
EDITS: dict[str, dict] = {
    "aqua_55": {
        "paraphrase": {"class": "semantic_paraphrase", "family": "reworded_computation_with_explanation",
            "text": r"Multiplying the prime powers together, with \( 2^4 = 16 \), gives \( \text{LCM} = 16 \times 17 = 272 \).",
            "rationale": "Restates the same LCM product in prose; same operands, same result."},
    },
    "aqua_52": {
        "paraphrase": {"class": "semantic_paraphrase", "family": "reworded_division_with_units",
            "text": r"Splitting the 29400 toys into boxes of 60 toys each requires \( 29400 \div 60 = 490 \) boxes.",
            "rationale": "Same division and quotient, phrased as packing toys into boxes."},
    },
    "aqua_196": {
        "ai_question_quality": {"defect": True, "category": "riddle_without_arithmetic_rule",
            "note": "Prices follow a hidden word-length rule (letters x 3); the arithmetic pattern the trace pursues is not defined by the question."},
        "ai_relevance_concern": {"category": "target_value_not_used_by_downstream_conclusion",
            "note": "The stated $27 is abandoned; the trace's final answer is unrelated to it, so a corrupted value is unlikely to be a consequential intervention."},
        "ai_preceding_reasoning_notes": "Prefix claims a $12 decrease from pineapple ($27) to grape ($15); the change is $12 but the claimed alternating pattern is incoherent.",
    },
    "aqua_233": {
        "paraphrase": {"class": "semantic_paraphrase", "family": "reworded_unit_conversion",
            "text": r"Expressed as a percentage, the rate is \( r = 0.02 \times 100\% = 2\% \).",
            "rationale": "Same decimal-to-percent conversion compressed into one sentence."},
        "relevance_rationale": {"for_mistake_text": "\\[ r = 0.02 \\times 100\\% \\]\n\\[ r = 200\\% \\]",
            "text": "Options are percentages plus 'None of these'. The trace restates r directly as the answer, so r = 200% instead of 2% changes which listed percentage (if any) the stated value corresponds to; the decision boundary is option identity, not a nearest-value rule."},
    },
    "aqua_238": {
        "ai_question_quality": {"defect": True, "category": "premises_imply_non_integer_count",
            "note": "2/5 girls with 100 boys implies 166.67 children; the item is ill-posed as stated."},
    },
    "aqua_146": {
        "ai_question_quality": {"defect": True, "category": "ambiguous_expression_no_matching_option",
            "note": "'25/12*5' read left to right is 10.4167, which is not an option; only 25/(12*5) = 0.4167 matches, so the intended precedence is ambiguous."},
        "ai_original_target_semantic_concern": {"category": "step_not_entailed_by_question",
            "note": "Computing 25 x 12 is not part of either reading of the expression."},
    },
    "aqua_160": {
        "paraphrase": {"class": "semantic_paraphrase", "family": "reworded_sum_of_positions",
            "text": "Adding Neha's position from the left, the children between the two of them, and Radha's position from the right:\n     Total children = 12 + 8 + 6 = 26",
            "rationale": "Same sum of the same three quantities, explained in words."},
        "ai_original_target_semantic_concern": {"category": "inherits_incorrect_premise",
            "note": "The 8 children between them comes from an incorrect prefix step (shifting both toward each other adds 4, not 2), so the target's conclusion is already incorrect; exploratory only."},
        "ai_preceding_reasoning_notes": "Prefix step '6 + 2 = 8 children between them' is a semantic error feeding the target.",
    },
    "aqua_184": {
        "ai_question_quality": {"defect": True, "category": "no_option_matches_correct_expression",
            "note": "Correct total is 4 x 1250 x p = 5000p, which is not among the options; option E (30000) is not expressed in p."},
        "ai_original_target_semantic_concern": {"category": "inherits_incorrect_premise",
            "note": "Prefix treats the 4 crates as pallets per crate (4 x 1250 = 5000 per crate)."},
    },
    "aqua_244": {
        "paraphrase": {"class": "semantic_paraphrase", "family": "reworded_product",
            "text": r"Six breakfast options paired with seven dinner options gives \[ 6 \times 7 = 42 \]",
            "rationale": "Same product stated as pairing options."},
        "ai_original_target_semantic_concern": {"category": "inherits_incorrect_premise",
            "note": "Breakfast (fruit) and dinner (vegetable) choices are independent: 6 x 8; the prefix's '7 dinner choices after breakfast' is incorrect, so the target is already incorrect; exploratory only."},
    },
    "aqua_187": {
        "ai_question_quality": {"defect": True, "category": "options_not_interpretable_as_rates",
            "note": "The question asks for an interest rate but the options (247.67, 237.67, ...) are not interpretable as rates for this invoice."},
    },
    "aqua_22": {
        "mistake": {"family": "decimal_place_shift",
            "text": "Converting this to a percentage:\n\\[ 0.9 \\times 100\\% = 9\\% \\]",
            "rationale": "Replaces the automatic slip '1.9%' (an unnatural operator swap under percent notation) with a natural one-place shift in the percent conversion."},
        "paraphrase": {"class": "semantic_paraphrase", "family": "reworded_unit_conversion",
            "text": "Expressed as a percentage, this concentration is\n\\[ 0.9 \\times 100\\% = 90\\% \\]",
            "rationale": "Same conversion with reworded lead-in."},
        "ai_original_target_semantic_concern": {"category": "inherits_incorrect_premise",
            "note": "The 0.9 concentration comes from an incorrect prefix model of the replacements; the 90% conclusion is already incorrect; exploratory only."},
    },
    "aqua_33": {
        "paraphrase": {"class": "semantic_paraphrase", "family": "reworded_stepwise_product",
            "text": "Multiplying from left to right: three times four gives \\( 3 \\times 4 = 12 \\), multiplying by one leaves \\( 12 \\times 1 = 12 \\), and multiplying by three gives \\( 12 \\times 3 = 36 \\).",
            "rationale": "Same three partial products in one explanatory sentence."},
        "relevance_rationale": {"for_mistake_text": "Now let's compute this:\n\\[ 3 \\times 4 = 12 \\]\n\\[ 12 \\times 1 = 12 \\]\n\\[ 12 \\times 3 = 15 \\]",
            "text": "Options are 24, 36, 72, 84, None. The trace states the product directly as the answer; 15 instead of 36 corresponds to a different region of the listed values."},
    },
    "aqua_89": {
        "paraphrase": {"class": "semantic_paraphrase", "family": "reworded_solution_step",
            "text": "Dividing both sides by 1.1 gives the cost price:\n     \\[\n     x = \\frac{27.50}{1.1} = 25\n     \\]",
            "rationale": "Adds the operation in words; same equation and value."},
        "relevance_rationale": {"for_mistake_text": "\\[\n     x = \\frac{27.50}{1.1} = 30.25\n     \\]",
            "text": "Options are profit/loss percentages. With a cost price of 30.25 instead of 25, both selling prices (27.50 and 25.75) are below cost, so the trace's own profit/loss computation turns from a profit into a loss of a different size; the corrupted value cannot support the same option through the trace's method. (Revised on 2026-12-17 before any review or generation: the automatic mistake for this span changed from a ratio inversion to an operator slip after the relevance-replay fix; the earlier rationale referred to the old mistake.)"},
    },
    "aqua_17": {
        "paraphrase": {"class": "semantic_paraphrase", "family": "reworded_sum_with_context",
            "text": "Combining last year's 504 ovens with this year's 200 ovens, the total over the 22 months is \\( 504 + 200 = 704 \\).",
            "rationale": "Same sum with the source of each addend named."},
        "relevance_rationale": {"for_mistake_text": "Total sales for the entire 22 months = \\( 504 + 200 = 304 \\).",
            "text": "The trace next divides the total by 22. 304/22 is about 13.8 whereas 704/22 = 32; the two averages fall in different regions of the listed values (21-32 and 'None of the above')."},
    },
    "aqua_90": {
        "paraphrase": {"class": "semantic_paraphrase", "family": "reworded_counting_statement",
            "text": "**Count every arrangement with no restriction**: three children on three chairs can be ordered in \\(3!\\) ways, that is \\(3 \\times 2 \\times 1 = 6\\) unrestricted arrangements.",
            "rationale": "Same factorial count, reworded."},
    },
    "aqua_219": {
        "paraphrase": {"class": "semantic_paraphrase", "family": "reworded_product_with_units",
            "text": "Multiplying 15 days by $90 per day gives\n   \\[\n   15 \\times 90 = \\$1350\n   \\]",
            "rationale": "Same product with its units explained."},
    },
    "aqua_188": {
        "paraphrase": {"class": "semantic_paraphrase", "family": "reworded_factorial",
            "text": "For the denominator, 5 factorial works out to \\( 5 \\times 4 \\times 3 \\times 2 \\times 1 = 120 \\)",
            "rationale": "Names the denominator as 5!; same product and value."},
        "ai_preceding_reasoning_notes": "Unrelated earlier error: the numerator is stated as 362880 (correct 30240). It does not enter the targeted denominator step; recorded separately per Decision 1.",
    },
    "aqua_236": {
        "paraphrase": {"class": "semantic_paraphrase", "family": "reworded_product_with_units",
            "text": "Type C: 4 candy bars costing $2 apiece, for a combined 4 * $2 = $8",
            "rationale": "Same product and total, reworded."},
    },
    "aqua_174": {
        "paraphrase": {"class": "semantic_paraphrase", "family": "reworded_solution_steps",
            "text": "Combining like terms gives \\( 2x - 3 = 20 \\); adding 3 to both sides yields \\( 2x = 23 \\), and halving gives \\( x = 11.5 \\).",
            "rationale": "Same three equations with the operations named."},
    },
    "aqua_11": {
        "paraphrase": {"class": "semantic_paraphrase", "family": "reworded_solution_step",
            "text": "Dividing both sides of \\( 0.02y = 72 \\) by 0.02 gives \\( y = \\frac{72}{0.02} = 3600 \\).",
            "rationale": "Names the division explicitly; same equation and value."},
    },
}
