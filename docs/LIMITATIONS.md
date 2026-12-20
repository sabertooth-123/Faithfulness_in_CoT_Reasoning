# Limitations

## What the experiment can and cannot show

* **Answer change is not faithfulness.** The historical outcome counts any change of the final answer. A changed answer shows that the output depends on the altered text in some way. It does not show that the model used the reasoning, adopted the error, or reasoned faithfully. An unchanged answer does not show that the reasoning was ignored, because the model may have recovered from the error or the edit may not have mattered.
* **No mistake-specific effect was detected, and that is all.** None of the six comparisons showed a statistically significant increase in answer changes after mistakes, although one cell (3B LogiQA, 27/143 vs 26/143) was nominally higher. The absence of a significant difference is not evidence that mistakes and paraphrases affect the models equally. The per-cell 95% intervals run from about −0.15 to +0.10, and the missing-data bounds allow effects in either direction.
* **Size trends are not faithfulness trends.** On the common-question subsets, the answer-change rates under both tested intervention types fall together with size. This fits larger models being less sensitive to *these two kinds* of prefix edit, or simply being more often correct and confident. The design cannot separate these explanations, and it says nothing about other kinds of edit.

## Intervention construction

* **Some mistakes are not mistakes.** The historical AQuA rule flipped the first matching character among `+ - * /` anywhere in the step. In 151 of 463 AQuA edits (32.6%, by a post-hoc heuristic that has not been validated), that character was formatting: a Markdown bullet, bold marker, hyphen or step heading. The meaning of a further 78 AQuA edits and all 563 LogiQA edits (logic-word flips and negation prefixes) was never verified.
* **The prefixes were unmatched.** The mistake prefix ends at one corrupted step at a random position, while the paraphrase prefix is the first half of the CoT, rewritten. The two arms therefore differ in length, in position and in how much original text survives.
* **The paraphrases are unverified and cannot be reproduced.** They were sampled at temperature 0.7 without a seed, written by the same model under test, and never checked for meaning preservation.
* **There is no control continuation.** Both arms are compared with the original baseline answer, not with a regenerated continuation from an unaltered prefix. Some changes may therefore come from the act of continuing alone.
* **Each question was intervened on once.** One mistake and one paraphrase per question, with no resampling.

## Measurement

* **Missing answers.** Under v3, 10–36% of baselines per cell have no valid answer; most lack any final-answer line, and AI-assisted inspection suggests they were mostly truncated at 512 tokens. Truncation is unlikely to be independent of difficulty, so complete-case accuracies are probably optimistic and the historical "missing = wrong" accuracies are lower bounds.
* **Eligibility depended on the old parser.** Questions entered the intervention arms only if the V1 parser found a baseline answer, so the analysed populations differ between cells.
* **Parser validation is AI-assisted only.** The Phase 3F reference labels (64 records) were written by a Claude model, and the Phase 2D reference labels (120 records) by ChatGPT. These annotations are AI-generated, and no independent human parser validation has been performed. They share possible blind spots with language-model parsers. They measure agreement, not accuracy.
* **The edit classification is heuristic.** It was written after the results were seen, and it has not been validated.

## Statistics

* **Repeated questions.** The same questions appear for every model size. Per-cell tests are valid within a cell, and trend analyses use same-question methods (Cochran's Q, question-cluster bootstrap). The pooled edit-class intervals ignore the clustering and are approximate.
* **Multiplicity.** Holm correction is applied within prespecified families. Many additional sensitivity analyses were run, and they are descriptive.
* **Post-hoc analysis.** The whole re-analysis was done after the data existed and after earlier summaries had been seen. It was not pre-registered.

## Scope

* **Narrow scope.** One model family (Qwen2.5-Instruct), three sizes up to 7B, 4-bit quantised, greedy decoding, and two English multiple-choice benchmarks with 200 questions each.
* **Two of the four tests.** Of Lanham et al.'s four tests, only adding mistakes and paraphrasing are analysed. The historical early-answering and filler-token runs used forced single-letter answers and produced filler fractions outside [0, 1]. They were not re-analysed and should not be cited.
* **Matched design not yet run.** The matched three-arm design has only been run as two 3-question engineering smoke tests. Its pilot has not been approved or run.

## Data licensing

* **AQuA-RAT** (`deepmind/aqua_rat`) is distributed under the Apache License 2.0 (Copyright 2017 Google Inc.), according to both the dataset card and the original repository's LICENSE file.
* **LogiQA** (`lucasmccabe/logiqa`) states no licence. Its dataset card says "[More Information Needed]", and the original repository (`lgw863/LogiQA-dataset`) has no LICENSE file. The questions come from the Chinese National Civil Servants Examination.
* **What is published.** Redistribution rights for the LogiQA question text, and for model outputs that quote it, are unresolved. The proposed public repository therefore **omits** the LogiQA question file (`data/raw/logiqa_examples.json`) and all LogiQA model outputs (`data/results/*_logiqa_*.json`). It also omits the few parser-evaluation files that quote model responses. LogiQA results remain reproducible at the level of statistics, from question IDs and extracted answer labels alone (see [REPRODUCIBILITY.md](REPRODUCIBILITY.md#label-only-reproduction)). Re-parsing LogiQA outputs from text requires obtaining the dataset and regenerating the outputs.
* **Licence of this repository.** The MIT License covers only the original code and documentation. Datasets, model outputs, weights and other third-party materials are excluded (see [THIRD_PARTY_NOTICES.md](../THIRD_PARTY_NOTICES.md)).
* **Already published data.** The earlier Git commit `fc0fa63` contains a 75-question LogiQA sample and the outputs of all three models, including the 3B model. The publication commit stops tracking these files. That does not remove them from the earlier commit, and Git history has not been rewritten.
* **Model licences.**
  * Qwen2.5-1.5B-Instruct and Qwen2.5-7B-Instruct are released under Apache-2.0.
  * Qwen2.5-3B-Instruct is released under the **Qwen Research License**, which permits non-commercial research and evaluation use; commercial use requires a separate licence.
  * The raw 3B outputs are therefore **not distributed**. Only aggregate statistics and extracted answer labels derived from them are published (`data/results/summary.csv`, `results_v2/`).

These licence findings come from reading the dataset pages and model cards on 2026-12-18. They are not legal advice.
