"""Compare regenerated Phase 4/5 outputs with the expected outputs shipped in this package.

Usage:  python verify_outputs.py <regenerated_dir>
where <regenerated_dir> contains phase_4/ and phase_5/ as written by the documented commands.
CSV files must be byte-identical. JSON files are compared after removing the run timestamp.
Figures are checked for presence (PNG/SVG bytes can differ between matplotlib/font versions).
Exit status 0 only if every check passes.
"""
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
EXPECTED = HERE / "expected"


def sha(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def strip(d):
    if isinstance(d, dict):
        return {k: strip(v) for k, v in d.items() if k != "generated_utc"}
    if isinstance(d, list):
        return [strip(x) for x in d]
    return d


def main(regen):
    regen = Path(regen).resolve()
    failures, rows = 0, []
    for exp in sorted(EXPECTED.rglob("*")):
        if exp.is_dir():
            continue
        rel = exp.relative_to(EXPECTED)
        got = regen / rel
        if not got.exists():
            status = "MISSING"
        elif exp.suffix == ".csv":
            status = "identical" if sha(exp) == sha(got) else "DIFFERENT"
        elif exp.suffix == ".json":
            same = strip(json.loads(exp.read_text(encoding="utf-8"))) == strip(json.loads(got.read_text(encoding="utf-8")))
            status = "identical (timestamp ignored)" if same else "DIFFERENT"
        else:
            status = "present" + (" (bytes identical)" if sha(exp) == sha(got) else " (bytes differ; not compared)")
        failures += status in ("MISSING", "DIFFERENT")
        rows.append((rel.as_posix(), status))
    for r in rows:
        print(f"{r[1]:32s} {r[0]}")
    print(f"\n{len(rows)} files checked, {failures} failures")
    return 1 if failures or not rows else 0


if __name__ == "__main__":
    sys.exit(main(sys.argv[1] if len(sys.argv) > 1 else "out"))
