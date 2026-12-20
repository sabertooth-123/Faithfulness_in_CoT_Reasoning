# Reproducibility

The reproducibility work comes at four levels, and they are not equally achievable.

| Level | What it needs | Status |
|---|---|---|
| **Statistics from labels**: the seven main statistical tables (all intervals and tests in them) | Only `results_v2/phase_4/item_level_labels.csv` (question IDs, answer key, extracted labels; no text) | **Reproducible in the public repository**, byte for byte. Verified in a clean directory. |
| **Full re-analysis**: parse saved model outputs, replay the mistake edits, verify provenance, draw figures | The raw questions and historical outputs for both benchmarks and all three models | **Not possible from the public repository.** The LogiQA questions, all LogiQA outputs and the Qwen2.5-3B outputs are withheld (see [Data licensing](LIMITATIONS.md#data-licensing)). Verified on CPU with the complete local data, on Windows and independently on Linux. |
| **Mistake edits**: rebuild the 1,026 historical corrupted steps | Raw outputs plus `mistake_injection.py` | Replayed exactly inside the full re-analysis on the complete local data; not possible from the public files alone. |
| **Model outputs**: regenerate baselines, mistake continuations and paraphrases | CUDA GPU, model weights, bitsandbytes NF4, the original library versions | **Not reproduced.** The paraphrases were sampled without a seed, and the library versions of the historical runs were not recorded. |

## Label-only reproduction

This is the level that runs from the public repository, using only the Python 3.12 standard library:

```
python -m faithfulness_v2.experiment.label_only_reproduction results_v2/phase_4/item_level_labels.csv out/labels --expected results_v2
python -m unittest tests_v2/test_label_only.py -v
```

**How it works.** It rebuilds the analysis rows from the label table and calls the unchanged statistical functions, with the same seeds and the same order. Seven files are regenerated:
- `historical_results.csv`
- `paired_statistics.csv`
- `missing_data_bounds.csv`
- `size_trends.csv`
- `pooled_paired_difference.csv`
- `common_question_cells.csv`
- `common_question_trends.csv`

All seven are byte-identical to the published files.

**What it does not check.** It takes the extracted labels as given. It does not re-extract answers from text, replay the mistake edits, verify the provenance hashes, draw the figures or regenerate any model output. It is not a reproduction of the raw generations.

**Public test suite.** The public repository also contains the parser and scoring unit tests (`python -m unittest discover -s tests_v2`, 100 tests). Ten further test modules need withheld data and are not included.

**Package.** `python -m faithfulness_v2.experiment.label_only_package <zip>` builds a 30-file package that contains no question or model-output text. It was extracted into a new temporary directory outside the repository and run with an isolated interpreter (`python -E -s`, `PYTHONPATH` unset). All 7 files were byte-identical and all 3 tests passed.

## Full CPU re-analysis

This section documents how the published results were verified. It needs the withheld data (LogiQA questions and outputs, Qwen2.5-3B outputs) and cannot be run from the public repository.

### Requirements

* Python 3.12, plus `matplotlib` for the figures. The statistics use only the standard library.
* No GPU, PyTorch, transformers or model weights.
* The complete `data/raw/` and `data/results/` files for both benchmarks.

### Commands

```
python -m faithfulness_v2.experiment.phase4_analysis out/phase_4
python -m faithfulness_v2.experiment.phase4_figures out/phase_4
python -m faithfulness_v2.experiment.phase5_common_questions out/phase_5 --labels out/phase_4/item_level_labels.csv
python -m faithfulness_v2.experiment.phase5_figures out/phase_5
python -m unittest tests_v2/test_phase4.py tests_v2/test_phase5.py -v
```

**Run time.** About 30 seconds for the four analysis commands and about 40 seconds for the Phase 4/5 tests, on a laptop CPU.

**Writes.** The tests write only to temporary directories. They check that the 22 historical input files are byte-identical before and after the run.

**Package.** `python -m faithfulness_v2.experiment.phase5_package <zip>` builds a self-contained package. It contains the code, the inputs, the Phase 1B hash manifest, the tests, the expected outputs, a `verify_outputs.py` comparison script and a SHA-256 manifest. Because it contains LogiQA text and Qwen2.5-3B outputs, it is not part of the public release.

### Verification

Both environments ran the self-contained package (17 tests; 32 outputs checked by `verify_outputs.py`):

| Environment | Who ran it | Tests | Output check |
|---|---|---|---|
| Windows 11, Python 3.12.3, matplotlib 3.11.2; clean directory outside the repository, isolated interpreter | Repository verification | 17/17 passed | 32 files, 0 failures. Every CSV byte-identical; JSON identical apart from the run timestamp; PNG figures byte-identical; SVG figures differ only in embedded date and random clip-path IDs. |
| Linux, Python 3.12.16, matplotlib 3.10.8 | Independent reviewer | 17/17 passed | 32 files, 0 failures. Numerical outputs reproduced. Figure presence verified; figure image bytes differed across platforms. |

**What the verifier compares.**
- **CSV files:** byte for byte.
- **JSON files:** compared after removing the run timestamp.
- **Figures:** checked for presence only. PNG and SVG bytes depend on the matplotlib version, fonts and platform. A byte difference in a figure is therefore not a numerical discrepancy.

**First-attempt failure.** In the first Windows verification, one check failed. A cross-check file recorded its input's location, which depends on where the command is run. It now records the input's file name and SHA-256 instead, and the verifier was not relaxed.

**Earlier review ZIP.** An earlier review ZIP had omitted five required modules (`scoring.py`, `validation.py`, `experiment/__init__.py`, `config.py`, `schemas.py`). The package's file list now comes from an AST walk of all local imports.

## Regenerating model outputs (not verified)

**Pipeline.** The historical pipeline is `config.py`, `dataset.py`, `llm.py`, `baseline.py`, `prompts.py`, `tests/adding_mistakes.py` and `tests/paraphrasing.py`, with the unpinned `requirements.txt`.

**Requirements.** It needs:
- a CUDA GPU;
- access to the three Qwen2.5-Instruct checkpoints (one of which is under the non-commercial Qwen Research License);
- bitsandbytes.

**Not re-run.** The pipeline has not been re-run since the historical experiment. Its outputs would differ in any case: the paraphrases are unseeded, and NF4 kernels and library versions affect greedy decoding.

**Matched-design runner.** `python -m faithfulness_v2.experiment.cli` refuses to run inference without recorded human approval and explicit confirmation flags.
