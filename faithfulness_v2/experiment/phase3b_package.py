"""Build ``phase_3b_review.zip``: an allowlisted, self-contained Phase 3B review package.

Included: V2 source (all ``faithfulness_v2`` modules and ``__init__`` files),
CPU tests, the minimal test fixtures they read (AQuA questions, the 1.5B
baseline traces, Phase 3A manifests used by the re-audit), the V1 prompt
definition used for the instruction-equivalence check, all Phase 3B final
deliverables, and protocol docs. Excluded: model weights, credentials, backups,
virtual environments, caches, git metadata.
"""
from __future__ import annotations

import hashlib
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

README = """# Phase 3B review package

Start with `results_v2/phase_3b_final/PHASE_3B_SUMMARY.md`, then `pilot_review.md` (human review, all pending).

Run the CPU tests from the extracted folder with a Python environment equivalent to the project's `.venv`
(torch, transformers, tokenizers, jinja2). Real-tokenizer tests need the pinned Qwen2.5-1.5B-Instruct
tokenizer in the local Hugging Face cache, and are skipped otherwise:

    python -m unittest discover -s tests_v2 -p "test_*.py"

Expected inside this package: the Phase 3A/3B tests pass. Three earlier-phase tests (Phase 2C/2D:
`test_real_phase2b_files_are_preserved`, `test_actual_ai_annotation_matching_and_source`,
`test_historical_results_are_read_only`) read historical result files that are intentionally not shipped,
so they fail outside the full repository. In the full repository, all 155 tests pass
(`results_v2/phase_3b_final/test_results.txt`).

Not included: model weights, credentials, virtual environments, backups, git metadata, other research data.
"""

FORBIDDEN_PARTS =(".git/", ".venv/", "venv/", "__pycache__/", "backups/", "research_audit/", ".cache/", "huggingface/")
FORBIDDEN_SUFFIXES = (".safetensors", ".bin", ".pt", ".pth", ".gguf", ".ckpt", ".env", ".pem", ".key")
FORBIDDEN_NAMES = ("credentials.json", ".env", "token", ".netrc")


def _files(root: Path) -> list[Path]:
    files = sorted((root / "faithfulness_v2").rglob("*.py"))
    files += sorted((root / "faithfulness_v2").rglob("*.json"))
    files += sorted(p for p in (root / "tests_v2").rglob("*") if p.is_file() and p.suffix in (".py", ".json", ".txt"))
    files += [root / "prompts.py", root / "llm.py", root / "config.py",
              root / "data/raw/aqua_examples.json", root / "data/results/small_aqua_baseline.json",
              root / "results_v2/phase_3a/candidate_manifest.json", root / "results_v2/phase_3a/pilot_config.json",
              root / "results_v2/phase_3a/intervention_review.json"]
    files += sorted((root / "docs").glob("*.md"))
    files += sorted(p for p in (root / "results_v2/phase_3b_final").rglob("*") if p.is_file() and "runs" not in p.parts)
    return [p for p in files if "__pycache__" not in p.parts]


def build(root: str | Path = ".") -> Path:
    root = Path(root).resolve()
    archive = root / "phase_3b_review.zip"
    if archive.exists():
        raise FileExistsError(f"{archive} exists; refusing to overwrite (move it or choose a new name)")
    files = _files(root)
    missing = [str(p) for p in files if not p.is_file()]
    if missing:
        raise FileNotFoundError(f"package inputs missing: {missing}")
    names = [p.relative_to(root).as_posix() for p in files]
    for n in names:
        low = n.lower()
        if any(part in low for part in FORBIDDEN_PARTS) or low.endswith(FORBIDDEN_SUFFIXES) \
                or Path(low).name in FORBIDDEN_NAMES:
            raise ValueError(f"prohibited file in package allowlist: {n}")
    readme = README
    with ZipFile(archive, "w", compression=ZIP_DEFLATED) as zf:
        for p, n in zip(files, names):
            zf.write(p, n)
        zf.writestr("PACKAGE_README.md", readme)
    with ZipFile(archive) as zf:
        bad = zf.testzip()
        if bad:
            raise IOError(f"ZIP integrity check failed at {bad}")
        if sorted(zf.namelist()) != sorted(names + ["PACKAGE_README.md"]):
            raise IOError("package entry mismatch")
        for p, n in zip(files, names):
            if hashlib.sha256(zf.read(n)).hexdigest() != hashlib.sha256(p.read_bytes()).hexdigest():
                raise IOError(f"content mismatch for {n}")
    return archive


if __name__ == "__main__":
    a = build(".")
    with ZipFile(a) as zf:
        print(a, len(zf.namelist()), "entries", a.stat().st_size, "bytes")
