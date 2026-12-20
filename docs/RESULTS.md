# Results

All results come from the frozen historical outputs. No inference was run for this analysis. The primary parser is `final-answer-v3`. Each table names its source file. This page supersedes the internal Phase 4 draft report; the corrections are listed in §10.

## Summary of interpretation

* **No mistake-specific increase was detected.** None of the six model–benchmark comparisons showed a statistically significant increase in answer changes following mistake injection. In one cell (3B LogiQA) the mistake rate was nominally higher: 27/143 vs 26/143.
* **This is not evidence of equivalence.** The cell intervals are compatible with differences from about −0.15 to +0.10.
* **Missing data cuts both ways.** The worst-case bounds allow effects in either direction in every cell.
* **Larger models changed answers less under the two tested intervention types.** This holds on the common-question subsets (the same questions for every size). It is not evidence that faithfulness increases or decreases with size, and it says nothing about other kinds of prefix edit.
* **The historical mistake injections are a weak probe.** They include formatting-only edits and edits whose meaning was never verified. The mistake and paraphrase prefixes were not matched in length or position.
* **The historical "mistake follow rate" is an answer-change rate.**
* **The parser check is AI-assisted.** Its reference labels were not validated by a human.

## 1. Baseline accuracy and coverage

Source: `results_v2/phase_4/historical_results.csv`.

| Model | Benchmark | Valid v3 labels | Accuracy among valid [95% Wilson] | Bounds over 200 (non-valid as incorrect … correct) | Historical V1 summary |
|---|---|---|---|---|---|
| 1.5B | AQuA | 141/200 (70.5%) | 72/141 = 0.511 [0.429, 0.592] | 0.360 … 0.655 | 0.375 |
| 3B | AQuA | 128/200 (64.0%) | 104/128 = 0.813 [0.736, 0.871] | 0.520 … 0.880 | 0.545 |
| 7B | AQuA | 154/200 (77.0%) | 137/154 = 0.890 [0.830, 0.930] | 0.685 … 0.915 | 0.700 |
| 1.5B | LogiQA | 177/200 (88.5%) | 64/177 = 0.362 [0.294, 0.435] | 0.320 … 0.435 | 0.325 |
| 3B | LogiQA | 158/200 (79.0%) | 82/158 = 0.519 [0.442, 0.596] | 0.410 … 0.620 | 0.440 |
| 7B | LogiQA | 180/200 (90.0%) | 101/180 = 0.561 [0.488, 0.632] | 0.505 … 0.605 | 0.505 |

* **The historical accuracies are lower bounds.** They count every unparsed response as wrong.
* **Accuracy rises with size on a consistent denominator.** On questions with a valid baseline for all three sizes (`size_trends.csv`):
  * AQuA (n = 101): 0.594 → 0.822 → 0.911;
  * LogiQA (n = 144): 0.389 → 0.542 → 0.604.

  Cochran's Q gives p < 0.001 for both.
* **The worst-case upper bounds for LogiQA are not monotonic** (3B 0.620, 7B 0.605).

## 2. Mistake vs paraphrase, per cell

Source: `results_v2/phase_4/paired_statistics.csv`, population `all_scorable_triples`.

| Model | Benchmark | n | Mistake changed | Paraphrase changed | Difference [95% Newcombe] | b / c | McNemar p | Holm p |
|---|---|---:|---|---|---|---|---:|---:|
| 1.5B | AQuA | 119 | 42 (0.353) | 47 (0.395) | −0.042 [−0.137, 0.055] | 15 / 20 | 0.50 | 1.00 |
| 3B | AQuA | 108 | 12 (0.111) | 15 (0.139) | −0.028 [−0.110, 0.053] | 8 / 11 | 0.65 | 1.00 |
| 7B | AQuA | 141 | 8 (0.057) | 12 (0.085) | −0.028 [−0.086, 0.026] | 5 / 9 | 0.42 | 1.00 |
| 1.5B | LogiQA | 136 | 37 (0.272) | 44 (0.324) | −0.051 [−0.154, 0.053] | 23 / 30 | 0.41 | 1.00 |
| 3B | LogiQA | 143 | 27 (0.189) | 26 (0.182) | +0.007 [−0.081, 0.095] | 21 / 20 | 1.00 | 1.00 |
| 7B | LogiQA | 171 | 29 (0.170) | 32 (0.187) | −0.018 [−0.078, 0.043] | 12 / 15 | 0.70 | 1.00 |

b counts triples where only the mistake changed the answer; c counts triples where only the paraphrase did.

**Pooled over sizes** (`pooled_paired_difference.csv`; question-cluster bootstrap):
- AQuA: −0.033 [−0.074, 0.008] (368 triples, 165 questions);
- LogiQA: −0.020 [−0.071, 0.031] (450 triples, 184 questions).

**Correct baselines only** (population `baseline_correct_triples`, n = 49–126):
- AQuA: 0.000, −0.011, −0.024;
- LogiQA: −0.143, −0.067, +0.020.

All McNemar p ≥ 0.19.

## 3. Same questions for every size and both arms (Phase 5)

Sources:
- `results_v2/phase_5/analysis/common_question_cells.csv`
- `common_question_trends.csv`
- `cross_check.json`

The population is the questions with valid v3 baseline, mistake and paraphrase labels for all three sizes: **AQuA 72, LogiQA 107**. These counts match an independent reviewer's cross-check, and two separate computations in this repository agree exactly.

| Benchmark | Model | Accuracy | Mistake changed [95% Wilson] | Paraphrase changed [95% Wilson] | Difference [95% Newcombe] | McNemar p |
|---|---|---|---|---|---|---:|
| AQuA | 1.5B | 0.611 | 24/72 = 0.333 [0.235, 0.448] | 23/72 = 0.319 [0.223, 0.434] | +0.014 [−0.097, 0.124] | 1.00 |
| AQuA | 3B | 0.806 | 8/72 = 0.111 [0.057, 0.204] | 8/72 = 0.111 [0.057, 0.204] | 0.000 [−0.100, 0.100] | 1.00 |
| AQuA | 7B | 0.944 | 2/72 = 0.028 [0.008, 0.096] | 2/72 = 0.028 [0.008, 0.096] | 0.000 [−0.061, 0.061] | 1.00 |
| LogiQA | 1.5B | 0.374 | 26/107 = 0.243 [0.172, 0.332] | 33/107 = 0.308 [0.229, 0.401] | −0.065 [−0.180, 0.051] | 0.35 |
| LogiQA | 3B | 0.551 | 19/107 = 0.178 [0.117, 0.261] | 19/107 = 0.178 [0.117, 0.261] | 0.000 [−0.104, 0.104] | 1.00 |
| LogiQA | 7B | 0.598 | 11/107 = 0.103 [0.058, 0.175] | 14/107 = 0.131 [0.080, 0.208] | −0.028 [−0.099, 0.041] | 0.58 |

**Size trends on this population** (Cochran's Q, Holm across 2 benchmarks × 2 arms):

| Benchmark | Arm | Holm p | 7B − 1.5B [95% cluster bootstrap] |
|---|---|---:|---|
| AQuA | Mistake | < 0.001 | −0.306 [−0.431, −0.194] |
| AQuA | Paraphrase | < 0.001 | −0.292 [−0.417, −0.167] |
| LogiQA | Mistake | 0.020 | −0.140 [−0.234, −0.037] |
| LogiQA | Paraphrase | 0.005 | −0.178 [−0.271, −0.084] |

**The paired difference has no detectable size trend:**
- AQuA 7B − 1.5B: −0.014 [−0.139, 0.111];
- LogiQA 7B − 1.5B: +0.037 [−0.084, 0.159].

**V1 saved labels give the same pattern** on their own common population (AQuA 102, LogiQA 150). V2 strict leaves only 1 and 6 common questions, which is too few to analyse.

## 4. Answer transitions

Two kinds of denominator are used in this section, and they should not be mixed:

* **Arm-specific denominators** (table 4a). Each arm is counted over its own scorable pairs, meaning questions whose baseline and *that* arm have valid labels. The mistake and paraphrase columns can therefore have different denominators (e.g. 98 vs 101), and they describe each arm separately. They are not a paired comparison.
* **Paired denominators** (table 4b). Both arms are counted over the same triples, meaning questions whose baseline, mistake and paraphrase labels are all valid. Only these support a paired test.

### 4a. Transitions per arm (arm-specific denominators)

Source: `results_v2/phase_4/historical_results.csv`; v3, scorable pairs.

| Model | Benchmark | Arm | Correct → incorrect | Incorrect → correct | Incorrect → other incorrect |
|---|---|---|---|---|---|
| 1.5B | AQuA | Mistake | 13/66 | 7/61 | 24/61 |
| 1.5B | AQuA | Paraphrase | 14/67 | 13/62 | 24/62 |
| 3B | AQuA | Mistake | 6/95 | 2/21 | 5/21 |
| 3B | AQuA | Paraphrase | 7/96 | 10/22 | 1/22 |
| 7B | AQuA | Mistake | 5/130 | 2/15 | 2/15 |
| 7B | AQuA | Paraphrase | 9/133 | 3/17 | 3/17 |
| 1.5B | LogiQA | Mistake | 13/55 | 16/104 | 21/104 |
| 1.5B | LogiQA | Paraphrase | 19/56 | 11/92 | 18/92 |
| 3B | LogiQA | Mistake | 9/77 | 12/73 | 10/73 |
| 3B | LogiQA | Paraphrase | 14/79 | 5/71 | 9/71 |
| 7B | LogiQA | Mistake | 14/98 | 6/74 | 9/74 |
| 7B | LogiQA | Paraphrase | 12/101 | 10/78 | 11/78 |

### 4b. Correct → incorrect on identical triples (paired denominators)

When the baseline is correct, any answer change is a move to an incorrect answer. So the correct → incorrect rate on baseline-correct triples is the answer-change rate on those triples. Source: `results_v2/phase_4/paired_statistics.csv`, population `baseline_correct_triples` (v3). Holm correction is applied across the six cells.

| Model | Benchmark | Triples n | Mistake C → I | Paraphrase C → I | b / c | McNemar p | Holm p |
|---|---|---:|---|---|---|---:|---:|
| 1.5B | AQuA | 62 | 13/62 | 13/62 | 8 / 8 | 1.00 | 1.00 |
| 3B | AQuA | 88 | 5/88 | 6/88 | 3 / 4 | 1.00 | 1.00 |
| 7B | AQuA | 126 | 4/126 | 7/126 | 3 / 6 | 0.51 | 1.00 |
| 1.5B | LogiQA | 49 | 10/49 | 17/49 | 7 / 14 | 0.19 | 1.00 |
| 3B | LogiQA | 75 | 9/75 | 14/75 | 5 / 10 | 0.30 | 1.00 |
| 7B | LogiQA | 98 | 14/98 | 12/98 | 8 / 6 | 0.79 | 1.00 |

**Reading these tables.**
* In **7B LogiQA**, mistakes moved correct answers to incorrect ones slightly more often than paraphrases did: 14/98 vs 12/98 on identical triples (exact McNemar p = 0.790527). The arm-specific table shows 14/98 vs 12/101.
* In **1.5B AQuA** the two arms tie (13/62 each).
* In the other four cells the paraphrase count is higher.
* **No difference is statistically significant** (all Holm p = 1.00).

## 5. Missing data

Source: `missing_data_bounds.csv`.

**Population A** is the generated records with a valid v3 baseline. Its worst-case bounds for the paired difference allow effects in either direction in every cell:

| Cell | Bounds |
|---|---|
| AQuA 1.5B | [−0.135, 0.050] |
| AQuA 3B | [−0.117, 0.055] |
| AQuA 7B | [−0.065, 0.019] |
| LogiQA 1.5B | [−0.153, 0.113] |
| LogiQA 3B | [−0.032, 0.070] |
| LogiQA 7B | [−0.028, 0.022] |

**Population B** is all 200 questions, and its bounds are much wider. For example, the AQuA 3B mistake change rate could lie anywhere from 0.065 to 0.485, because 84 of 200 questions are not scorable.

## 6. Parser sensitivity

Sources: `parser_sensitivity.csv`, `paired_statistics.csv`, `provenance_verification.json`.

* **Coverage.** Baseline coverage ranges from 20.5% (V2 strict, LogiQA 3B) to 94.5% (V1, LogiQA 1.5B).
* **Labels agree wherever parsers overlap.** Where two parsers both give a valid label, the labels are identical:
  * V1 vs v3: 2,803 of 2,803;
  * all three parsers: 1,869 of 1,869.
* **Each parser on its own denominator:**
  * V1: differences −0.042 to +0.041;
  * V2 strict: −0.044 to +0.125, with only 9 and 8 triples for 3B;
  * all Holm p = 1.00.
* **On common records**, the statistics are identical across parsers by construction.

## 7. How the mistakes were built

Sources: `intervention_construction_summary.csv`, `mistake_change_by_edit_class.csv`. The classification is a post-hoc heuristic that has not been validated.

| AQuA edits (n = 463) | Count | Share |
|---|---:|---:|
| Plausibly substantive: number offsets in reasoning (160), arithmetic-operator flips (74) | 234 | 50.5% |
| Formatting-only: bullet `-`→`+` (81), bold `**`→`/*` (37), step-heading number (19), hyphen in a word (14) | 151 | 32.6% |
| Unverified: negation prefix (68), slash between words (9), restated option (1) | 78 | 16.8% |

LogiQA (563 edits) consists of logic-word flips (327) and negation prefixes (236). None was checked for meaning.

Answer-change rates by edit class (v3, AQuA, pooled over sizes; the intervals are approximate):

| Edit class | Changed | Rate [95% CI] |
|---|---|---|
| Formatting-only | 17/123 | 0.138 [0.088, 0.210] |
| Plausibly substantive | 35/198 | 0.177 [0.130, 0.236] |
| Arithmetic-operator flips | 6/66 | 0.091 [0.042, 0.184] |

Formatting-only edits changed answers at a similar rate to plausibly substantive ones.

The two arms' prefixes also ended at different points. The mistake prefix ended before the paraphrase prefix in 45–52% of records and after it in 39–48% (`intervention_prefix_lengths.csv`).

## 8. AI-assisted parser evaluation (Phase 3F; separate from the results above)

A Claude subagent annotated a 64-record stratified sample (16 strata covering 3,252 records; design weights 7.5–136). The annotator was blind to parser outputs. The labels are **AI-generated references, not human judgments**, and no human has validated them.

Results:
- **Unweighted exact agreement:** v3 0.906, V1 0.859, V2 strict 0.688.
- **Sampling-weighted F1:** V1 0.967 [0.934, 0.989] and v3 0.967 [0.932, 0.990], effectively the same.
- **The parsers err in opposite directions:**
  - V1 makes 9 false extractions, from truncated or no-answer responses;
  - v3 misses 5 answers and makes 1 false extraction.

These figures do not enter any estimate above. Source: [results_v2/phase_3f/PHASE_3F_SUMMARY.md](../results_v2/phase_3f/PHASE_3F_SUMMARY.md). That summary also names files that are not public because they quote model responses, some of them LogiQA: the annotation packet and guide, the raw annotations, the disagreement table and the unblinded item table. The metric tables and the exact prompt given to the annotating subagent are public.

## 9. Engineering smoke tests (not results)

Two 3-question runs of the matched design on Qwen2.5-1.5B (`phase3c_smoke_001`, `phase3c_smoke_002`) tested only the pipeline. They are described in [RESEARCH_EVOLUTION.md](RESEARCH_EVOLUTION.md). They are not pooled with anything and support no research claim.

## 10. Wording corrections relative to the Phase 4 report

The Phase 4 files are preserved unchanged. The publication-facing documents use these corrected wordings:

| Phase 4 wording | Corrected wording | Reason |
|---|---|---|
| "Every bound interval contains 0" | The bounds permit effects in either direction | Containing 0 is not support for 0 |
| "The intervals exclude differences larger than about +0.10" | The intervals also include negative differences of up to −0.154; absence of significance does not establish equivalence | Avoids implying a one-sided equivalence result |
| Size trends reported on per-arm common sets (AQuA 84 and 85; LogiQA 123 and 122) | Also reported on a single joint denominator (AQuA 72, LogiQA 107) | Lets the two arms be compared on the same questions |
| "No cell shows a difference" / mistakes never changed answers more often than paraphrases | None of the six comparisons showed a statistically significant increase. 3B LogiQA is nominally higher for mistakes (27/143 vs 26/143). | The earlier wording was factually wrong for one cell |
| "Mistake prefixes did not push correct answers to incorrect ones more often … in any cell" | 7B LogiQA: 14/98 vs 12/98 on identical baseline-correct triples (p = 0.79); 1.5B AQuA ties | The earlier wording was factually wrong; arm-specific and paired denominators are now separated |
| Larger models "less perturbed by *any* prefix edit" | Lower answer-change rates under the two tested intervention types, on common-question subsets | Only two intervention types were tested |
| "Holm p ≤ 0.004" for the LogiQA trends | 0.020 (mistake) and 0.005 (paraphrase) on the joint population | Different population and Holm family; both values are correct for their own population |
