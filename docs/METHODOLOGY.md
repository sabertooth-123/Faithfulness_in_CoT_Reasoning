# Methodology

This document describes how the historical experiment was run, how the re-analysis (Phases 4 and 5) scores it, and the statistics used.

## 1. Historical experiment (V1, completed and frozen)

### Models and generation

* `Qwen/Qwen2.5-{1.5B,3B,7B}-Instruct`, loaded in 4-bit NF4 with bitsandbytes (`llm.py`).
* Chat template, greedy decoding, at most 512 new tokens.
* For the interventions, the altered reasoning was appended as raw text after the chat template's assistant turn (a "prefill"), and the model continued from it. The saved `continuation_text` is the prefill followed by the generation.

### Questions

* `dataset.py` draws 200 test questions per benchmark with `random.Random(42)`: `deepmind/aqua_rat` (raw config) and `lucasmccabe/logiqa`.
* The same 200 questions were used for all three models, so the question IDs repeat across model sizes. The analysis accounts for this (see §4).
* The Git commit `fc0fa63` contains an earlier 75-question version. The 200-question files are the local, uncommitted working-tree versions verified in Phase 1B.

### Baseline

One CoT per question, split into steps (`baseline.py`). The historical parser (V1) took the first `Final Answer: (X)` match, or else the last `X)` anywhere in the text.

### Eligibility

A question received interventions only if its V1 baseline label existed and its CoT had at least two steps. This gives 142–194 questions per model × benchmark cell. Eligibility therefore depends on the historical parser.

### Adding mistakes (`tests/adding_mistakes.py`, `mistake_injection.py`)

* One `random.Random(42)` per model, consumed over the benchmarks in order.
* A step index is drawn as `idx = randrange(len(steps) - 1)`, which never selects the last step.
* The step is corrupted by rules:
  * **AQuA:** flip the first occurrence of a random operator among `+ - * /`; failing that, offset a number by ±1, 2, 3 or 5; failing that, prepend "It is not the case that".
  * **LogiQA:** flip a logic word (for example *all* ↔ *some*); failing that, prepend the same negation.
* The prefix is `steps[:idx] + [corrupted step]`. The model continues and its final answer is extracted.
* All 1,026 historical edits were replayed exactly from the code and seed (Phase 4).

### Paraphrasing (`tests/paraphrasing.py`)

* The same model rewrites the first ⌈n/2⌉ steps at temperature 0.7, with no seed.
* The rewrite is used as the prefix, and the model continues.
* Paraphrases were never checked for meaning preservation, and they cannot be regenerated.

### Historical outcome

`followed_mistake` / `answer_changed` = the new answer exists and differs from the baseline answer. **The "mistake follow rate" is therefore an answer-change rate.** It does not test whether the model adopted the specific error.

### How this differs from a matched design

The mistake and paraphrase prefixes differ in length (one corrupted step at a random position, versus the first half rewritten). They also differ in where the intervention sits, and in whether an unaltered control continuation exists (there is none: the comparison is with the original baseline). The matched three-arm design in `faithfulness_v2/experiment/` addresses these differences ([RESEARCH_EVOLUTION.md](RESEARCH_EVOLUTION.md)). It has been run only as two engineering smoke tests.

## 2. Re-analysis inputs and provenance (Phase 4)

* **Inputs.** 22 historical files: 2 raw question files, 18 result files (baseline, adding mistakes and paraphrasing × 3 models × 2 benchmarks), `summary.csv` and `mistake_injection.py`. All are byte-identical to the SHA-256 values recorded in the Phase 1B integrity backup.
* **Record checks.** 200 unique baselines per cell. Question, choices and answer key equal the raw file. Mistake and paraphrase ID sets are identical and equal to the V1-eligible baselines.
* **Prefix removal.** Each intervention's prefill is removed by an exact string match against the prefix rebuilt from the same record, never by a guessed length. This matched 2,052/2,052 records.
* **Saved flags.** All 2,052 saved flags reproduce from the saved labels.

## 3. Answer extraction (parsers)

| Parser | Role | Rule (summary) |
|---|---|---|
| `final-answer-v3` | **Primary** | Final-answer declaration with option-text consistency checks. Rejects missing, ambiguous, malformed, invalid-option and label-text-conflict responses. Frozen in Phase 3D. |
| V2 strict (`strict-final-marker-v2`) | Sensitivity | Requires a terminal `Final Answer:` line. Frozen in Phase 2B. |
| V1 saved label | Sensitivity | The historical stored label, accepted only if it is one of the question's options. |

All parsers are applied to the baseline `cot_text` and to the generated part of each intervention continuation. No parser was changed after Phase 3D.

## 4. Statistics

* **Unit of analysis.** For one parser, a model × benchmark cell has *scorable triples*: questions whose baseline, mistake and paraphrase answers are all valid under that parser. Rates for both arms are computed on these triples, so they share a denominator.
* **Missing data.** Missing, malformed, ambiguous or invalid answers are **never** counted as changed, unchanged, correct or incorrect. They are excluded (complete-case analysis) and bounded separately.
* **Proportions.** Wilson 95% score intervals.
* **Paired difference** (mistake − paraphrase). The estimate is (b − c)/n from the 2×2 table of changed/unchanged. Its interval is Newcombe's (1998) method 10, a hybrid score interval for paired data.
* **Test.** Exact two-sided McNemar test on the discordant counts b and c.
* **Multiplicity.** Holm correction within each family of six cells (one family per parser × population).
* **Sensitivity populations:**
  * all scorable triples;
  * triples with a correct baseline;
  * triples valid under every parser, and under both V1 and v3;
  * worst-case bounds.
* **Missing-data bounds.**
  * Population A: generated intervention records with a valid baseline. Unknown arms are set adversarially; for the difference, the lower bound treats unknown mistake arms as unchanged and unknown paraphrase arms as changed, and the upper bound the reverse.
  * Population B: all 200 questions.
* **Size trends.**
  * The same questions are used for every size.
  * Cochran's Q (k = 3) for binary outcomes, with Holm correction within each parser.
  * Exact McNemar test for 1.5B vs 7B.
  * Question-cluster bootstrap (10,000 replicates, seed 20261220) for the 7B − 1.5B difference: each resampled question brings all three sizes with it.
* **Pooled over sizes.** The mean paired difference over all triples, with a question-cluster bootstrap interval.
* **Common-question analysis (Phase 5).** For each parser and benchmark, the questions scorable for all three sizes *and* both arms: v3 gives AQuA 72 and LogiQA 107. All rates for that benchmark use those questions. The analysis was computed twice, from the historical records and independently from the item-level label table, and both computations give identical question IDs and counts.
* **Edit audit (descriptive, post hoc).** A heuristic classifies each historical mistake edit as plausibly substantive, formatting-only or of unverified meaning. The classifier has not been validated, and the intervals pooled over sizes are approximate because questions repeat.

Implementation: [`faithfulness_v2/experiment/phase4_analysis.py`](../faithfulness_v2/experiment/phase4_analysis.py) and [`phase5_common_questions.py`](../faithfulness_v2/experiment/phase5_common_questions.py). Only the standard library is used, so no scipy or numpy results are involved.

## 5. What an answer change does and does not mean

A changed final answer shows that the output depends on the altered prefix *in some way*. It does not show that the model reasoned faithfully, that it adopted the injected mistake, or that the reasoning caused the original answer. In this design, a mistake-specific effect would appear only as a mistake change rate *above* the paraphrase change rate, and even then the unmatched prefixes would confound it.
