# AI assistance disclosure

**Summary.** AI assistance was substantial across the project. The author has confirmed extensive use of AI coding assistants. That use covers the earlier implementation as well as debugging, the audit, the statistical analysis and the documentation. This page does not estimate percentages or assign individual files to individual tools, because the repository does not record that information reliably.

## Where AI assistance was used

AI coding assistants worked in the repository under the author's instructions. They were used for:

* **Implementation:**
  * the experiment code, including the original replication;
  * the `faithfulness_v2` package (answer parsers, scoring, and the matched three-arm experiment);
  * the re-analysis code.
* **Debugging:**
  * diagnosing parser failures;
  * diagnosing intervention-construction defects;
  * diagnosing token-boundary problems in the smoke tests.
* **Auditing:**
  * the integrity backup and provenance checks;
  * the comparison of the local data with the committed data;
  * the review of claims against the repository.
* **Statistical analysis:**
  * the choice and implementation of the paired tests, intervals, multiplicity correction, missing-data bounds and size-trend analyses.
* **Documentation:**
  * this README and `docs/`;
  * the figures and the internal phase reports.

The repository's working records show that more than one assistant was used: **OpenAI Codex** in earlier phases and **Claude** (Anthropic), through Claude Code, in later phases. The exact division of work between them is not recorded and is not stated here.

The author directed the work and set its constraints, reviewed the outputs, arranged independent review of the findings, made all approval decisions and is responsible for the published claims.

## AI-generated reference annotations

The answer-extraction parsers were evaluated against reference labels written by AI models:

| Evaluation | Sample | Reference labels written by |
|---|---|---|
| Phase 2D | 120 responses, stratified sample | ChatGPT |
| Phase 3F | 64 records, stratified sample; the annotator was blind to parser outputs and the labels were frozen by SHA-256 before comparison | A Claude subagent |

**These reference annotations are AI-generated.** They are not human judgments and not ground truth. **No independent human validation of any parser has been performed.** Parser agreement figures in this repository therefore measure agreement with an AI reference, not accuracy, and they are not used in any accuracy or answer-change estimate.

## AI inside the experiment (not assistance)

* **Paraphrases.** The paraphrases in the historical paraphrasing arm were written by the Qwen2.5 model under test, at temperature 0.7. They are experimental material.
* **Mistakes.** The historical mistakes were produced by fixed string rules (`mistake_injection.py`), not by a language model.
* **Edit classes.** The post-hoc classification of those edits is a rule-based heuristic. No model judged individual edits.

## Human decisions on record

* **Smoke tests.** The author approved the items used in the two engineering smoke tests, through content-hash-bound review files.
* **Pilot.** The 10-item pilot proposed for the matched design has not been approved and has not been run.
* **Approvals.** No approval or annotation was created by an AI system on the author's behalf.

## Process incidents involving AI-written code

These were found and corrected during the project and are disclosed for completeness:

1. **Phase 2D outputs overwritten.** A test overwrote earlier analysis outputs (confidence intervals and figures) whenever the full suite ran. The files were restored byte-exact from an archived copy, and the test now writes to a temporary directory.
2. **Model weights loaded by a test.** A test invoked the real smoke-test command. After the smoke items were approved, one suite run loaded model weights onto the GPU, and the run aborted before generating any token. The test was changed so that it cannot reach inference.
