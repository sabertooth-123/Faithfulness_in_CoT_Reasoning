"""Build the self-contained Phase 4/5 CPU reproducibility package (a ZIP).

The file list is explicit and was derived from an AST walk of every local import reachable
from phase4_analysis, phase4_figures, phase5_*, tests_v2/test_phase4.py and test_phase5.py,
plus the runtime import of the root mistake_injection.py and every data file the code opens.

Usage:  python -m faithfulness_v2.experiment.phase5_package <zip_path>
"""
from __future__ import annotations

import hashlib
import json
import sys
import zipfile
from pathlib import Path

SOURCES = [
    "faithfulness_v2/__init__.py",
    "faithfulness_v2/parsing.py",
    "faithfulness_v2/parsing_v3.py",
    "faithfulness_v2/rescore.py",
    "faithfulness_v2/scoring.py",
    "faithfulness_v2/validation.py",
    "faithfulness_v2/experiment/__init__.py",
    "faithfulness_v2/experiment/config.py",
    "faithfulness_v2/experiment/schemas.py",
    "faithfulness_v2/experiment/phase4_analysis.py",
    "faithfulness_v2/experiment/phase4_figures.py",
    "faithfulness_v2/experiment/phase5_common_questions.py",
    "faithfulness_v2/experiment/phase5_figures.py",
    "mistake_injection.py",
    "tests_v2/test_phase4.py",
    "tests_v2/test_phase5.py",
    "research_audit/phase_1b/BACKUP_MANIFEST.json",
    "data/results/summary.csv",
]
SUPPORT = "results_v2/phase_5/package_support"
EXPECTED = {"results_v2/phase_4": "expected/phase_4", "results_v2/phase_5/analysis": "expected/phase_5"}


def data_files() -> list[str]:
    out = [f"data/raw/{b}_examples.json" for b in ("aqua", "logiqa")]
    for m in ("small", "medium", "large"):
        for b in ("aqua", "logiqa"):
            for c in ("baseline", "adding_mistakes", "paraphrasing"):
                out.append(f"data/results/{m}_{b}_{c}.json")
    return out


def build(root: Path, zip_path: Path) -> dict:
    entries: list[tuple[str, Path]] = [(p, root / p) for p in SOURCES + data_files()]
    for p in sorted((root / SUPPORT).iterdir()):
        entries.append((p.name, p))
    for src, dst in EXPECTED.items():
        for p in sorted((root / src).rglob("*")):
            if p.is_file() and p.suffix in (".csv", ".json", ".png", ".svg"):
                entries.append((f"{dst}/{p.relative_to(root / src).as_posix()}", p))
    missing = [a for a, p in entries if not p.exists()]
    if missing:
        raise FileNotFoundError(missing)
    manifest = {"description": "Self-contained CPU reproducibility package for the Phase 4/5 historical re-analysis",
                "files": [{"path": a, "sha256": hashlib.sha256(p.read_bytes()).hexdigest(), "bytes": p.stat().st_size}
                          for a, p in entries]}
    zip_path.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(zip_path, "w", zipfile.ZIP_DEFLATED) as z:
        for a, p in entries:
            z.write(p, a)
        z.writestr("MANIFEST.json", json.dumps(manifest, indent=1))
    return {"zip": str(zip_path), "n_files": len(entries) + 1}


if __name__ == "__main__":
    print(build(Path(".").resolve(), Path(sys.argv[1] if len(sys.argv) > 1 else "results_v2/phase_5/phase4_5_cpu_reproducibility_package.zip")))
