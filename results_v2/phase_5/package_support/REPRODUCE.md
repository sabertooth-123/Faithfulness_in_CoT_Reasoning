# Reproducing the Phase 4 / Phase 5 CPU analysis

This package re-analyses the frozen historical model outputs. It runs **no model inference**,
loads **no model weights** and needs **no GPU**. Everything it needs is inside this folder.

## Requirements

* Python 3.12 (tested with 3.12.3 on Windows 11; the code uses only the standard library plus matplotlib).
* `matplotlib` (tested with 3.11.2), listed in `requirements-analysis.txt`.

```
python -m venv .venv
# Windows: .venv\Scripts\activate    macOS/Linux: source .venv/bin/activate
python -m pip install -r requirements-analysis.txt
```

## Commands (run from the folder that contains this file)

```
python -m faithfulness_v2.experiment.phase4_analysis out/phase_4
python -m faithfulness_v2.experiment.phase4_figures out/phase_4
python -m faithfulness_v2.experiment.phase5_common_questions out/phase_5 --labels out/phase_4/item_level_labels.csv
python -m faithfulness_v2.experiment.phase5_figures out/phase_5
python -m unittest discover -s tests_v2 -v
python verify_outputs.py out
```

`verify_outputs.py` compares every regenerated CSV byte-for-byte with `expected/`, compares the
JSON files with the run timestamp removed, and checks that every figure was produced.
The full analysis takes a few minutes on a laptop CPU (10,000-replicate bootstraps).

## What is included

| Path | Role |
|---|---|
| `faithfulness_v2/` | parsers (v2, v3; frozen), scoring helpers, Phase 4 and Phase 5 analysis and figure code |
| `mistake_injection.py` | historical mistake-corruption rules, used to replay all 1,026 historical edits |
| `data/raw/` | the 200 sampled AQuA-RAT and LogiQA questions per benchmark (see dataset licences below) |
| `data/results/` | historical baseline, adding-mistakes and paraphrasing outputs for the three model sizes, plus the historical `summary.csv` |
| `research_audit/phase_1b/BACKUP_MANIFEST.json` | SHA-256 of every historical file at the time of the integrity backup |
| `tests_v2/test_phase4.py`, `tests_v2/test_phase5.py` | unit and end-to-end tests; they write only to temporary directories |
| `expected/` | the published outputs, for comparison |
| `MANIFEST.json` | SHA-256 of every file in this package |

Not included: the generation pipeline (`llm.py`, `baseline.py`, `tests/*.py`), which needs a GPU and
model weights and is not needed to reproduce the analysis; the Phase 3F parser evaluation inputs.

## Dataset licences

`data/raw/` contains 200 questions sampled from each of AQuA-RAT and LogiQA, and `data/results/`
quotes them. Check the licence terms of both datasets before redistributing this package; see
`docs/REPRODUCIBILITY.md` in the main repository.
