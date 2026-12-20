"""Build the self-contained Phase 3A review ZIP from an explicit allowlist."""
from __future__ import annotations
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

def build_review_zip(root: str | Path = ".") -> Path:
    root=Path(root).resolve()
    archive=root/"phase_3a_review.zip"
    files=[root/"faithfulness_v2"/"__init__.py",root/"faithfulness_v2"/"parsing.py"]
    files += sorted((root/"faithfulness_v2"/"experiment").glob("*.py"))
    files += sorted((root/"faithfulness_v2"/"experiment"/"configs").glob("*.json"))
    files += [root/"tests_v2"/"test_phase3a.py",
       root/"docs"/"phase3a_experimental_protocol.md",root/"docs"/"phase3a_architecture.md"]
    out=root/"results_v2"/"phase_3a"
    for name in ("PHASE_3A_SUMMARY.md","pilot_config.json","candidate_inventory.csv","candidate_manifest.json",
       "candidate_preparation_manifest.json","intervention_review.json","intervention_review_instructions.md",
       "exclusion_summary.csv","test_results.txt","implementation_limitations.md","next_steps.md"):
        files.append(out/name)
    missing=[str(p) for p in files if not p.is_file()]
    if missing: raise FileNotFoundError(f"review package inputs missing: {missing}")
    names=[p.relative_to(root).as_posix() for p in files]
    forbidden=(".git/","data/raw/","data/results/","research_audit/","backups/",".venv/","venv/","__pycache__/")
    if any(any(part in name for part in forbidden) for name in names):
        raise ValueError("review package allowlist includes prohibited research data, backups, or cache")
    with ZipFile(archive,"w",compression=ZIP_DEFLATED) as zf:
        for path,name in zip(files,names): zf.write(path,name)
    with ZipFile(archive) as zf:
        bad=zf.testzip()
        if bad: raise IOError(f"ZIP integrity check failed at {bad}")
        if len(zf.namelist()) != len(names): raise IOError("review package entry count mismatch")
    return archive

if __name__=="__main__": print(build_review_zip())
