"""Build the label-only reproduction package (no question or model-output text).

Usage:  python -m faithfulness_v2.experiment.label_only_package <zip_path>
"""
from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from pathlib import Path

SOURCES = [
    "faithfulness_v2/__init__.py", "faithfulness_v2/parsing.py", "faithfulness_v2/parsing_v3.py",
    "faithfulness_v2/rescore.py", "faithfulness_v2/scoring.py", "faithfulness_v2/validation.py",
    "faithfulness_v2/experiment/__init__.py", "faithfulness_v2/experiment/config.py",
    "faithfulness_v2/experiment/schemas.py", "faithfulness_v2/experiment/phase4_analysis.py",
    "faithfulness_v2/experiment/phase5_common_questions.py",
    "faithfulness_v2/experiment/label_only_reproduction.py",
    "tests_v2/test_label_only.py",
    "results_v2/phase_4/item_level_labels.csv",
    # the published copies the test compares against, kept at their repository paths
    "results_v2/phase_4/historical_results.csv", "results_v2/phase_4/paired_statistics.csv",
    "results_v2/phase_4/missing_data_bounds.csv", "results_v2/phase_4/size_trends.csv",
    "results_v2/phase_4/pooled_paired_difference.csv",
    "results_v2/phase_5/analysis/common_question_cells.csv",
    "results_v2/phase_5/analysis/common_question_trends.csv",
]
EXPECTED = {"results_v2/phase_4/": "expected/phase_4/", "results_v2/phase_5/analysis/": "expected/phase_5/"}


def build(root: Path, zip_path: Path) -> dict:
    entries = [(p, root / p) for p in SOURCES]
    for p in SOURCES[14:]:
        for src, dst in EXPECTED.items():
            if p.startswith(src):
                entries.append((dst + p[len(src):], root / p))
    entries.append(("REPRODUCE_LABELS.md", root / "results_v2/phase_5/label_only_support/REPRODUCE_LABELS.md"))
    missing = [a for a, p in entries if not p.exists()]
    if missing:
        raise FileNotFoundError(missing)
    man = {"description": "Label-only statistical reproduction package; contains no question or model-output text",
           "files": [{"path": a, "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "bytes": p.stat().st_size}
                     for a, p in entries]}
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for a, p in entries:
            z.write(p, a)
        z.writestr("MANIFEST.json", json.dumps(man, indent=1))
    return {"n_files": len(entries) + 1, "bytes": zip_path.stat().st_size}


if __name__ == "__main__":
    print(build(Path(".").resolve(), Path(sys.argv[1] if len(sys.argv) > 1 else "results_v2/phase_5/label_only_reproduction_package.zip")))
