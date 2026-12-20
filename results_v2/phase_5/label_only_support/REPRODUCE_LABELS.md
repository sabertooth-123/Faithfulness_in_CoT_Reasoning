# Label-only statistical reproduction

This package reproduces every statistical table of the re-analysis from extracted answer labels
alone. It contains **no question text and no model-generated text**, only question IDs, the dataset
answer letter and the label each parser extracted (`results_v2/phase_4/item_level_labels.csv`).

**Requirements.** Python 3.12. The standard library is enough; no third-party packages are needed.

**Commands** (run from the folder that contains this file):

```
python -m faithfulness_v2.experiment.label_only_reproduction results_v2/phase_4/item_level_labels.csv out --expected expected
python -m unittest discover -s tests_v2 -v
```

The first command rebuilds 7 CSV files and compares each one byte for byte with the published
copies in `expected/`. It exits with status 0 only if every file is identical.

**What this does and does not check.**
- **Checked:** counts, rates, Wilson and Newcombe intervals, exact McNemar tests, Holm adjustment,
  missing-data bounds, Cochran's Q, the question-cluster bootstraps and the common-question analysis.
- **Not checked:** answer extraction from text (the parsers) and the provenance checks (replay of the
  mistake edits, prefix removal, backup hashes). Those need the raw model outputs; see
  `docs/REPRODUCIBILITY.md` in the repository.

`MANIFEST.json` lists the SHA-256 of every file.
