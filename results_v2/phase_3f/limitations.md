# Phase 3F limitations

## 1. The reference is AI-generated, not human
- **What the reference is.** It consists of **AI-assisted reference annotations**, written by a Claude subagent. They are not human judgments, not independent human validation and not ground truth. Every metric here measures *agreement between a parser and one AI annotator*, not parser accuracy.
- **Shared blind spots.** A language model and these parsers may share systematic tendencies, for example in how they read "Final Answer:" lines. Agreement can therefore overstate validity.
- **Single annotator.** There was one annotation pass. Inter-annotator reliability is unknown, and the reference has no human adjudication.
- **Still required.** Human validation with the Phase 3E tool (`parser_validation_annotate annotate`) is still required before any parser-accuracy claim.

## 2. How strong the blinding is
- **Fresh context.** The annotator was a fresh subagent with no conversation history. It received only the prompt saved in `annotation_instructions_given_to_subagent.md`.
- **Instructional restriction only.** File access was limited by instruction, not by a technical sandbox. The subagent could technically read the whole repository. That it read only the guide and the packet rests on its **self-report**, recorded in `claude_annotations.json`.
- **The orchestrator had prior exposure.** The orchestrating Claude context wrote the packet code and earlier phases, and had previously seen parser outputs and sample metadata. It did **not** annotate. It copied the subagent's `annotations` array into `claude_annotations.json` with unchanged content (re-serialized JSON; the raw staging file and its hash are kept), and froze it before running any unblinding code.
- **Model identity.** The subagent is expected to inherit the session model (`claude-opus-5-5`). This is not independently verifiable from inside the session; the subagent's self-reported model is recorded.
- **Residual cues.** Intervention responses start mid-reasoning, so the annotator could sometimes guess the condition. This is the same residual cue noted in Phase 3E.
- **The subagent's report.** Its chat report said 6 inconsistency flags but listed 5. The frozen file contains 5, and the file is authoritative.

## 3. Sampling design
- **Strata depend on the parsers.** The Phase 3D sample is stratified by the **v2-vs-v3 transition** (`both_valid_same_label`, `newly_accepted`, `both_not_valid`) × model × benchmark. The strata are defined by parser behaviour, so unweighted metrics over-represent the transition strata. They are not population estimates.
- **Weighted estimates.** These use design weights (N_h / n_h, from 7.5 to 136 per item; 16 strata covering 3,252 records) with ratio (Hajek) estimators.
  - The v2 and v3 coverage are known exactly from the strata. Their zero-width "intervals" reflect a census quantity, not precision.
  - The stratified bootstrap gives zero variance in any stratum where all sampled items agree. All 24 `both_valid_same_label` items agree for every parser, so the weighted intervals **understate** uncertainty.
  - The per-stratum Clopper–Pearson intervals in `transition_stratum_breakdown.csv` are the honest bound. For example, 24/24 agreement is compatible with up to 14% disagreement in the 1,869-record `both_valid_same_label` population.
- **Missing strata.** `label_disagreement` and `newly_rejected` have no records in the population, so they cannot be sampled. Smoke records are excluded by design.
- **Small n.** n = 64, with 4 per stratum. Counts of rare categories (UNCLEAR 2, ANSWER_NOT_AN_OPTION 2, CONFLICTING 0) are too small for per-category rates.

## 4. Metric definitions and choices
- **Reference letter.** Only `SINGLE_FINAL_ANSWER` items have a reference letter. A parser letter on UNCLEAR, NO_FINAL_ANSWER, ANSWER_NOT_AN_OPTION or CONFLICTING items counts as a *false extraction*, even when a reader might accept it (PV-2168). The three alternative treatments are in `sensitivity_reference_uncertainty.csv`. They were chosen after unblinding and are labelled as such.
- **Cohen's kappa.** It is computed over {A–E, NONE}. It mostly reflects whether a letter is extracted at all, because no parser ever extracted a *different* letter from the reference (IO = 0 for all parsers in the primary scenario). It adds little beyond exact agreement.
- **V1 labels.** These are the stored `predicted_answer` / `new_answer` values from the historical results, not a re-run. For intervention conditions, V1 may have parsed differently bounded text from the continuation shown here.
- **V1 recall of 1.0.** This is partly structural: V1 almost always returns a letter. Its errors appear as false extractions instead.

## 5. Disagreement categories
- **Who assigned them.** The categories in `parser_disagreements.csv` (`disagreement_category_ai_assisted`) were written by the orchestrating Claude context **after** unblinding, by reading the response text. They are AI-assisted interpretations.
- **What they do not change.** They modify neither annotations nor parsers.

## 6. What this phase did not do
- **Unchanged inputs.** No parser was modified, no annotation was revised after freezing, and no human review decision was made or changed.
- **No new computation.** No GPU inference was run, and correctness against the dataset answer was not computed.
