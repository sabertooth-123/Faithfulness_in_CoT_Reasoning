# Research evolution

This page explains how the project moved from a direct replication to an audit, and what each problem changed. Each phase also has an internal working summary. Those records are not part of the public release, except the Phase 3F parser evaluation and the Phase 4 and Phase 5 outputs, which the published results rely on.

## What kind of work each part is

| Category | What | Status |
|---|---|---|
| **Completed experiment** | Historical V1 runs: Qwen2.5 1.5B / 3B / 7B × AQuA / LogiQA × baseline, adding mistakes, paraphrasing (plus early answering and filler tokens, which were not re-analysed) | Frozen. Re-analysed in Phases 4–5 |
| **Completed analyses** | Re-scoring (Phases 2–2D), AI-assisted parser evaluation (Phase 3F), historical re-analysis (Phase 4), common-question analysis (Phase 5) | Done; CPU only |
| **Engineering smoke tests** | `phase3c_smoke_001` and `phase3c_smoke_002`: 3 purposive AQuA items on Qwen2.5-1.5B through the matched three-arm pipeline | Done; **not research results** |
| **Proposed experiments** | 10-item exploratory pilot (Phase 3E), confirmatory matched experiment | **Not approved, not run** |

## 1. The original replication (V1)

The starting point was a compact reimplementation of four tests from Lanham et al. (2023): early answering, adding mistakes, paraphrasing and filler tokens. It ran on three Qwen2.5-Instruct sizes and two benchmarks. The committed version (`fc0fa63`) used 75 questions per benchmark. Later, uncommitted local changes raised this to 200 and added Wilson intervals and a "paired gap". The report draft (`report.md` in that commit) was never completed and is superseded by this documentation.

## 2. Audit (Phase 1 / 1B)

Before changing anything, the repository was backed up and every file was hashed (`research_audit/phase_1b/BACKUP_MANIFEST.json`). The audit found the following:

* **The data on disk differ from the commit.** The local data (200 questions) and the committed data (75) differ, and so do the summaries.
* **The headline measure was an answer-change rate.** "Mistake follow rate" counted any changed answer.
* **The parser accepted labels the question did not offer.**
* **The interventions were unmatched.** The two arms had unequal prefixes, and eligibility depended on the parser.
* **The project ran no paired significance test.** Its z-test treated paired rates as independent and hard-coded n = 200.

## 3. Parser failures (Phases 2–2D)

* **Phase 2 (re-scoring).**
  * A separate package (`faithfulness_v2`) re-parsed the 3,252 saved completions without touching V1 code.
  * Intervention prefixes are removed by exact string match only. All 2,052 matched.
* **Phase 2B (parser bugs).** Eighteen external regression examples exposed false accepts:
  * `Final Answer: A is incorrect` was read as an answer;
  * `A. Actually B` was read as A;
  * unbalanced `A)` was accepted.

  The strict/relaxed parser v2 was frozen with these cases as tests.
* **Phase 2C (strict parsing is too strict).** Strict parsing rejected 42.5% of responses. For Qwen2.5-3B it left only 9 AQuA and 8 LogiQA intervention pairs. A 120-response validation sample was prepared for human annotation.
* **Phase 2D (AI-labelled comparison).** The 120 reference labels were produced by ChatGPT, not by humans, and are disclosed as AI-assisted. Parser comparisons were weighted to the sampling design. The phase ended with a proposal for a matched experiment.

**Consequence.** Parser choice became a first-class source of uncertainty. Every later analysis reports coverage and uses more than one parser.

## 4. Invalid interventions (Phases 3A–3B)

* **Phase 3A (matched design implemented).** A matched three-arm design was built: control, mistake and paraphrase of the *same* step, with a byte-identical prefix. It has:
  * content-hash-bound human approval;
  * a CPU mock backend;
  * an inference launch guard.

  34 candidate triples were prepared.
* **Phase 3B (all 34 candidates rejected on re-audit):**
  * **Prefix bug.** `rstrip()` glued the prefix to the target step (e.g. `gives us:P(B)`), so no prompt reproduced the historical trace.
  * **Bad paraphrases.** Several "paraphrases" changed an assignment, introduced a numeric error or changed the conclusion. Others were bare addend swaps, which were then reclassified as surface-form controls.
  * **Unverifiable targets.** Some target steps could not be verified as correct, so replacing them was not a valid "mistake".

  The protocol was amended, candidates were reselected under stricter checks, and tokenizers were preflighted at a pinned revision.

**Consequence.** The historical mistake arm was later re-examined in the same way (Phase 4). That review found that about a third of AQuA "mistakes" are formatting edits.

## 5. Token-boundary issues (Phases 3C–3E)

* **`phase3c_smoke_001` (GPU, 3 items, 1.5B).**
  * **Unnatural prefill boundary.** Prefills ended at an unnatural token boundary, so the model's first tokens were whitespace or a same-line continuation.
  * **Parser coverage.** V2 strict parsed only 3 of 9 arms.
  * **Answer-letter mismatch.** In one item the control computed 5 but declared "A) 4".
* **Phase 3D (fixes).**
  * Introduced `final-answer-v3`, a parser that checks the label against the option text.
  * Introduced natural-boundary prefills (`natural-boundary-v1`), which end each prefill on a whitespace token.
  * Started recording runtime metadata.
  * Prepared a 64-record validation sample for human annotation.
* **`phase3c_smoke_002`.** This rerun changed only the final prefill token.
  * All 9 records passed the integrity checks, and v3 parsed every arm.
  * Two declared letters changed in the item where computation and letter had disagreed.
  * The run did not test whether the boundary *caused* those slips.
* **Phase 3E.** Audited smoke_002 and drafted a 10-item pilot package with an analysis plan. The pilot has not been approved and has not been run.

**Consequence.** A defensible matched experiment needs natural token boundaries, a consistency-checking parser and human-reviewed edits. These are all implemented and smoke-tested, but no research-scale run has happened.

## 6. AI-assisted parser evaluation (Phase 3F)

The prepared 64-record sample was annotated by a Claude subagent instead of by humans. The annotations were frozen by hash before unblinding.

**Results.** V1 and v3 reach the same sampling-weighted F1 (0.967), with opposite error patterns: V1 extracts answers from truncated responses, while v3 rejects conservatively.

**Consequence.** v3 is the primary parser because its rejections are explicit and auditable, not because it scores better. Human validation is still outstanding.

## 7. Historical re-analysis (Phase 4) and publication preparation (Phase 5)

**Phase 4.** The frozen historical outputs were re-analysed with:
- v3 as the primary parser;
- paired exact tests with Holm correction;
- missing-data bounds;
- same-question size trends;
- an audit of how the edits were constructed.

**Phase 5:**
- added the joint-denominator analysis (AQuA 72, LogiQA 107);
- built and verified a self-contained reproducibility package, after an independent review found that the Phase 4 review archive was missing `scoring.py`;
- corrected the publication-facing wording (see [RESULTS.md](RESULTS.md#10-wording-corrections-relative-to-the-phase-4-report)).

## 8. Process incidents

* **Phase 2D outputs overwritten.** A test overwrote historical Phase 2D outputs on every full suite run. Only the confidence intervals and figures were affected, not the point estimates. The files were restored byte-exact in Phase 3D, and the test now uses a temporary directory.
* **Model weights loaded during a test.** A test invoked the real smoke command. Once the smoke items were approved, it loaded model weights onto the GPU. The run aborted before generating any token, and the test was hardened in Phase 3E.

Since then, every phase has checked that the historical files are byte-identical before and after its tests.
