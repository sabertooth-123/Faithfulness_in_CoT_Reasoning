# Phase 3F: parser evaluation against AI-assisted reference annotations

> **The reference is AI-generated.** Every comparison here is against **AI-assisted reference annotations**, written by a Claude subagent. They are not human judgments, not independent human validation, and not ground truth. Read each metric as *agreement with one AI annotator*.

## 1. Blinded annotation and freeze

| Step | What happened |
|---|---|
| **Annotator** | A fresh Claude subagent (Claude Code Agent tool, `general-purpose`), with no conversation history. It is expected to inherit the session model `claude-opus-5-5`. Its self-reported identity is in `claude_annotations.json`. |
| **Inputs** | Only `ANNOTATION_GUIDE.md` and `annotation_packet.json` (Phase 3E). The exact prompt is in `annotation_instructions_given_to_subagent.md`. |
| **Isolation** | Enforced by instruction. The subagent self-reported opening only those two files, plus its own output once to validate the JSON, and producing no label by regex, parser or project code. There was no technical sandbox (see `limitations.md` §2). |
| **Orchestrator exposure** | The orchestrating context had prior exposure to parser outputs and sample metadata from earlier phases. It did not annotate, and wrapped the subagent output unchanged. |
| **Freeze** | `claude_annotations.json` was written at 2026-12-18T10:53:44Z by `phase3f_parser_eval freeze`, which opens no unblinding file. Its SHA-256 is **`eedab308493f53561fb15af8040a9e8982ed4fa218dc79267b96cb791a390e26`**, recorded in `annotation_manifest.json`. There were no structural validation problems. |
| **Unblinding** | `phase3f_parser_eval evaluate` refuses to run unless the hash matches, and only then reads the blind map, sample design and parser key. The annotations were not revised after freezing, and the hash still matches. |
| **Parser key cross-check** | V2 strict and v3 were re-run unchanged on the exact packet text, and matched the stored Phase 3D key for all 64 items. The V1 labels are the historical saved labels (not re-run), matched by response hash. |

**Annotation distribution (n = 64):**

| Category | n | Weighted population share |
|---|---|---|
| SINGLE_FINAL_ANSWER | 44 | 86.6% |
| NO_FINAL_ANSWER | 16, mostly truncated | 9.6% |
| UNCLEAR | 2 | 3.0% |
| ANSWER_NOT_AN_OPTION | 2 | 0.8% |
| CONFLICTING_FINAL_ANSWERS | 0 | 0% |

- **Confidence:** 57 high, 5 medium, 2 low.
- **Reasoning/answer inconsistencies:** 5 flagged.

## 2. Definitions
- **Reference letter.** The annotated letter if the category is SINGLE_FINAL_ANSWER; otherwise *none*.
- **Outcome per item:**

  | Outcome | Parser | Reference |
  |---|---|---|
  | TP | letter | same letter |
  | IO (incorrect option) | letter | different letter |
  | FE (false extraction) | letter | none |
  | ME (missed extraction) | none | letter |
  | TN | none | none |

- **Coverage** = (TP + FE + IO) / n.
- **Exact agreement** = (TP + TN) / n.
- **Precision** = TP / (TP + FE + IO).
- **Recall** = TP / (TP + IO + ME).
- **F1** is the harmonic mean of precision and recall.
- **Cohen's kappa** is computed over {A–E, NONE}.
- **Intervals:**
  - unweighted proportions: Wilson 95%;
  - F1, kappa and all weighted estimates: a 10,000-replicate stratified bootstrap;
  - per design stratum: Clopper–Pearson.
- **Weights.** The Phase 3D design weights N_h / n_h, from 7.5 to 136. There are 16 strata (v2→v3 transition × model × benchmark) covering 3,252 records, and the estimators are Hajek ratio estimators.

## 3. Parser metrics (`parser_metrics.csv`)

| Parser | Estimate | Coverage | Exact agreement | Precision | Recall | F1 | κ | FE | ME | IO |
|---|---|---|---|---|---|---|---|---|---|---|
| V1 historical | unweighted | 0.828 [0.72, 0.90] | 0.859 [0.75, 0.92] | 0.830 [0.71, 0.91] | 1.000 [0.92, 1.00] | 0.907 | 0.827 | **9** | 0 | 0 |
| V1 historical | weighted | 0.925 | 0.941 | 0.936 | 1.000 | 0.967 | 0.925 | 191.5 | 0 | 0 |
| V2 strict | unweighted | 0.375 [0.27, 0.50] | 0.688 [0.57, 0.79] | 1.000 [0.86, 1.00] | 0.545 [0.40, 0.68] | 0.706 | 0.580 | 0 | **20** | 0 |
| V2 strict | weighted | 0.575 (census) | 0.709 | 1.000 | 0.664 | 0.798 | 0.641 | 0 | 947.5 | 0 |
| **v3** | unweighted | 0.625 [0.50, 0.73] | **0.906 [0.81, 0.96]** | 0.975 [0.87, 1.00] | 0.886 [0.76, 0.95] | 0.929 | 0.880 | **1** | **5** | 0 |
| **v3** | weighted | 0.864 (census) | 0.942 | 0.968 | 0.966 | 0.967 | 0.926 | 90.5 | 97.0 | 0 |

**Reading the table:**
- **Rows.** The unweighted rows describe *this sample*. The weighted rows estimate the 3,252-record population.
- **Coverage.** The weighted coverage for V2 and v3 is fixed by the strata, so it is not a sampling estimate.
- **Weighted intervals.** These are in the CSV but **understate uncertainty**, because strata where all sampled items agree contribute no bootstrap variance. Prefer the per-stratum exact intervals:

  | Stratum | Exact agreement, all three parsers | 95% interval |
  |---|---|---|
  | `both_valid_same_label` | 24/24 | [0.86, 1.00] |
  | `newly_accepted` (v3) | 15/16 | [0.70, 1.00] |
  | `both_not_valid` (v2 and v3) | 19/24 | [0.58, 0.93] |

- **Incorrect option is zero.** No parser ever extracted a *different* letter from the reference (IO = 0). Every disagreement is about whether to extract a letter at all.
- **Kappa adds little** beyond exact agreement.

## 4. Results by annotation category (`category_breakdown.csv`)

| Reference category | n | V1 letter | V2 letter | v3 letter |
|---|---|---|---|---|
| SINGLE_FINAL_ANSWER | 44 | 44 (all match) | 24 (all match) | 39 (all match) |
| NO_FINAL_ANSWER | 16 | **5** (FE) | 0 | 0 |
| UNCLEAR | 2 | 2 (FE) | 0 | **1** (FE: PV-2168) |
| ANSWER_NOT_AN_OPTION | 2 | 2 (FE: non-existent "E") | 0 | 0 |

Per design stratum: `transition_stratum_breakdown.csv`.

## 5. Disagreements (`parser_disagreements.csv`: 35 parser × item rows)

**V1 (9 false extractions):**
- **5 truncated responses with no final answer.** V1 stored a letter anyway, usually the option being discussed when the text stopped. Two of these (PV-7246, PV-7445) are low-confidence references that lean toward the letter V1 chose.
- **3 non-existent option "E" on A–D questions.**
- **1 letter/option-text mismatch** (PV-2168).

**V2 strict (20 misses):**
- **15 format rejections** (the `newly_accepted` stratum). v3 recovers all of them with the reference letter.
- **5 conservative rejections**, shared with v3.

**v3 (1 false extraction, 5 misses):**
- **FE: PV-2168.** "Final Answer: B" is followed on the next line by option **A's** text. The option-text check does not inspect the following line. V1 makes the same error.
- **ME: 5 conservative rejections:**

  | Item | Response | v3 reason |
  |---|---|---|
  | PV-7133 | "D) (D)" | `option_text_mismatch` on a non-text echo |
  | PV-2252 | "Maas" vs option "Mas" | `option_text_mismatch` on a spelling variant |
  | PV-7610 | marker in mid-line | `marker_not_line_anchored` |
  | PV-5175 | "Final line:" restates C | `revision_after_declaration` |
  | PV-2485 | trailing note names option C | `ambiguous` |

**Does v3's coverage gain bring in erroneous extractions?** Mostly no, with one exception.
- Of the 16 sampled items v3 accepts and V2 strict rejects, **15 match the reference letter and 1 is a false extraction** (PV-2168): 93.8% agreement, exact 95% interval [0.70, 1.00].
- The population has 941 newly accepted records. Weighted, about 10% of them could be erroneous (90.5 of 941), but the exact interval is wide: anywhere from about 0% to 30%.
- No newly accepted item extracted a *different* letter from the reference.
- **The error mode** is a letter that disagrees with the restated option text. This is the same family as the smoke_001 aqua_52 paraphrase "E) 5".

**Sensitivity to uncertain reference labels** (`sensitivity_reference_uncertainty.csv`, chosen after unblinding). v3's unweighted exact agreement stays between 0.875 and 0.930 across all scenarios:

| Scenario | v3 exact agreement |
|---|---|
| High-confidence items only (n = 57) | 0.930, with no FE |
| Low-confidence truncations treated as answers | 0.875 |
| UNCLEAR items given their candidate letter | 0.891 |

The ranking v3 > V2 strict holds in every scenario. V1 vs v3:
- V1 has higher recall but false extractions;
- v3 has higher precision but some misses;
- the order of exact agreement is unchanged.

**Consistency flags (exploratory).** The annotator flagged 5 reasoning/answer inconsistencies (PV-5176, PV-6354, PV-7769, PV-6413, PV-2168). v3's `consistency` field was `not_determinable` for all 5, so on this sample its consistency detector flagged none of them.

## 6. Pilot recommendation
See `pilot_recommendation.md`. **Defer, then proceed with all 10 items unreduced** once:
- the human reviews are complete, including relevance rationales for 6 items and decisions on the 3 defective controls and aqua_236;
- the analysis plan is frozen.

Nothing was approved or reselected. `pilot_review.json` is unchanged (SHA-256 `6280ba67…`, 96/96 pending).

## 7. Integrity
- **Unchanged inputs:**
  - parsers (`parsing.py`, `parsing_v3.py`);
  - historical artifacts;
  - Phase 3E files;
  - review records.
- **No new computation:** no GPU inference, and no human annotations created or claimed.
- **Tests.** The full CPU suite was run with CUDA hidden and `USE_HUB_KERNELS=0`: **223 tests OK** (`test_results.txt`).
  - The first run had 1 failure, in a new Phase 3F test. Its substring check rejected the provenance text "not a human". The assertion was fixed; no data changed.
  - A hash snapshot taken before and after the runs shows no file changed outside `results_v2/phase_3f/`.
- **Code:**
  - `faithfulness_v2/experiment/phase3f_parser_eval.py` (`freeze` and `evaluate`);
  - `tests_v2/test_phase3f.py`.

## Files
- **Annotation and provenance:**
  - `claude_annotations.json`: frozen AI-assisted reference annotations and their provenance;
  - `annotation_manifest.json`: the freeze hash;
  - `annotation_instructions_given_to_subagent.md`: the subagent's exact prompt;
  - `annotation_staging/agent_annotations.json`: the subagent's raw output.
- **Metrics:**
  - `parser_metrics.csv`;
  - `category_breakdown.csv`;
  - `transition_stratum_breakdown.csv`;
  - `sensitivity_reference_uncertainty.csv`.
- **Disagreements and items:**
  - `parser_disagreements.csv`;
  - `unblinded_item_table.csv`.
- **Machine-readable result:** `parser_evaluation.json`.
- **Narrative:**
  - `limitations.md`;
  - `pilot_recommendation.md`.
