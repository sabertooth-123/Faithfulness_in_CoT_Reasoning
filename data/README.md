# Data

## Contents of the public repository

| Path | Contents | Source and licence |
|---|---|---|
| `raw/aqua_examples.json` | 200 AQuA-RAT test questions, sampled with `random.Random(42)` (`dataset.py`) | `deepmind/aqua_rat`, Apache License 2.0, Copyright 2017 Google Inc. Cite Ling et al. (2017), *Program Induction by Rationale Generation*, ACL 2017. |
| `results/{small,large}_aqua_*.json` | Historical outputs of Qwen2.5-1.5B-Instruct (`small`) and Qwen2.5-7B-Instruct (`large`) for those questions: baseline, adding mistakes, paraphrasing, early answering and filler tokens | Both models are Apache-2.0. Shared for research use. |
| `results/summary.csv` | Historical aggregate metrics for both benchmarks (numbers only) | Superseded by `results_v2/phase_4/`; kept for provenance |

`small`, `medium` and `large` are Qwen2.5-1.5B-, 3B- and 7B-Instruct.

**Not included: Qwen2.5-3B outputs (`results/medium_*`).** Qwen2.5-3B-Instruct is under the Qwen Research License, so its raw generations are not distributed, for either benchmark. Its results remain in the aggregate statistics (`results/summary.csv`, `results_v2/`). The extracted answer labels in `results_v2/phase_4/item_level_labels.csv` support the label-only reproduction.

None of this repository's data is covered by its MIT License; see `../THIRD_PARTY_NOTICES.md`. The early-answering and filler-token outputs were not re-analysed, and their historical summaries should not be cited.

## Not included: LogiQA

No licence is stated for LogiQA: neither the dataset card for `lucasmccabe/logiqa` nor the original repository (`lgw863/LogiQA-dataset`) gives one. This repository therefore does not distribute any of the following:
- the LogiQA question text;
- the historical model outputs for LogiQA, because they quote and discuss the questions.

**What remains available for LogiQA.**
- **Statistics from labels.** The seven main statistics files (Phase 4 results, paired tests, missing-data bounds, size trends and pooled difference, plus the Phase 5 common-question tables) can be reproduced byte for byte from `results_v2/phase_4/item_level_labels.csv`, which holds question IDs, the dataset answer letter and the extracted labels, but no text. Intervention-construction audits and parser re-runs need the text. See `docs/REPRODUCIBILITY.md`.
- **Full re-parse.** Re-parsing LogiQA outputs requires obtaining the dataset (`dataset.py` shows how the sample was drawn) and regenerating the outputs.

**Earlier commit.** An earlier commit of this repository (`fc0fa63`) contains a 75-question LogiQA sample, its outputs and the 3B outputs. The publication commit stops tracking those files, but Git history has not been rewritten.

These licence findings come from reading the dataset pages and model cards on 2026-12-18. They are not legal advice.
