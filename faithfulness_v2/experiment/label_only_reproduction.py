"""Label-only statistical reproduction of the Phase 4/5 results.

Input: ``item_level_labels.csv`` only (question IDs, the dataset answer letter and the
answer label each parser extracted for the baseline, mistake and paraphrase arms; a
non-valid label is written as ``<status>``, an arm never generated as an empty cell).
It contains no question text and no model-generated text.

The frozen statistical functions of ``phase4_analysis`` and ``phase5_common_questions``
are called unchanged on rows rebuilt from that table, in the same order and with the
same seeds, and the resulting CSV files are compared byte for byte with the published
ones. Nothing here re-parses text, so this checks the *statistics*, not the parsers or
the provenance checks (edit replay, prefix removal, backup hashes), which need the
raw outputs.

Usage:
  python -m faithfulness_v2.experiment.label_only_reproduction <labels_csv> <out_dir> [--expected <dir>]

  <dir> may be the repository's ``results_v2`` folder (or any folder with ``phase_4/`` and
  ``phase_5/`` holding the published CSVs).
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
from collections import defaultdict
from pathlib import Path

from . import phase4_analysis as A
from . import phase5_common_questions as P

OUTPUTS_P4 = ("historical_results.csv", "paired_statistics.csv", "missing_data_bounds.csv",
              "size_trends.csv", "pooled_paired_difference.csv")
OUTPUTS_P5 = ("common_question_cells.csv", "common_question_trends.csv")


def _arm(value: str) -> dict | None:
    return None if value == "" else value


def rows_from_labels(path: Path) -> list[dict]:
    """Rebuild the analysis rows (labels and statuses only) in file order."""
    out = []
    with Path(path).open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            row = {"model": r["model"], "benchmark": r["benchmark"], "question_id": r["question_id"], "gold": r["gold"]}
            for arm in ("baseline", "mistake", "paraphrase"):
                if r[f"{arm}_v3"] == "":
                    row[arm] = None
                    continue
                row[arm] = {}
                for parser in A.PARSERS:
                    v = r[f"{arm}_{parser}"]
                    row[arm][parser] = ({"label": None, "status": v[1:-1]} if v.startswith("<")
                                        else {"label": v, "status": "valid"})
            out.append(row)
    return out


def run(labels: str | Path, out_dir: str | Path) -> dict:
    rows = rows_from_labels(Path(labels))
    out = Path(out_dir)
    (out / "phase_4").mkdir(parents=True, exist_ok=True)
    (out / "phase_5").mkdir(parents=True, exist_ok=True)
    cells = defaultdict(list)
    for r in rows:
        cells[(r["model"], r["benchmark"])].append(r)

    # Same assembly order as phase4_analysis.run (which is not modified).
    hist, paired, bounds = [], [], []
    for parser in A.PARSERS:
        fam_all, fam_cor = [], []
        for m in A.MODELS:
            for b in A.BENCHMARKS:
                g = cells[(m, b)]
                hist += A.cell_long_rows(g, parser, m, b)
                fam_all.append(A.paired_row(g, parser, m, b, "all_scorable_triples"))
                fam_cor.append(A.paired_row(g, parser, m, b, "baseline_correct_triples", restrict_correct=True))
                bounds += A.bounds_rows(g, parser, m, b)
        for fam, name in ((fam_all, "all_scorable_triples"), (fam_cor, "baseline_correct_triples")):
            for r, a in zip(fam, A.holm([r["mcnemar_exact_p"] for r in fam])):
                r["holm_adjusted_p"] = A._r(a, 6)
                r["holm_family"] = f"{parser}|{name}|6 model-benchmark cells"
        paired += fam_all + fam_cor
    common = []
    for m in A.MODELS:
        for b in A.BENCHMARKS:
            for parser in A.PARSERS:
                common.append(A.paired_row(cells[(m, b)], parser, m, b, "common_triples_valid_under_all_parsers",
                                           parsers_common=A.PARSERS))
            for parser in ("v3", "v1_saved"):
                common.append(A.paired_row(cells[(m, b)], parser, m, b, "common_triples_valid_under_v1_and_v3",
                                           parsers_common=("v3", "v1_saved")))
    for parser in A.PARSERS:
        for popn in ("common_triples_valid_under_all_parsers", "common_triples_valid_under_v1_and_v3"):
            fam = [r for r in common if r["parser"] == parser and r["population"] == popn]
            for r, a in zip(fam, A.holm([r["mcnemar_exact_p"] for r in fam])):
                r["holm_adjusted_p"] = A._r(a, 6)
                r["holm_family"] = f"{parser}|{popn}|6 cells"
    paired += common
    trends = []
    for parser in A.PARSERS:
        t = A.size_trends(rows, parser)
        binary = [r for r in t if r["cochran_q_p"] is not None]
        for r, a in zip(binary, A.holm([r["cochran_q_p"] for r in binary])):
            r["holm_adjusted_p"] = A._r(a, 6)
        trends += t
    pooled = [x for parser in A.PARSERS for x in A.pooled_gap(rows, parser)]
    for name, data in zip(OUTPUTS_P4, (hist, paired, bounds, trends, pooled)):
        A._write_csv(out / "phase_4" / name, data)

    c5, t5 = [], []
    for parser in A.PARSERS:
        pop = P.common_population(rows, parser)
        c5 += P.cell_rows(pop, parser)
        t5 += P.trend_rows(pop, parser)
    A._write_csv(out / "phase_5" / OUTPUTS_P5[0], c5)
    A._write_csv(out / "phase_5" / OUTPUTS_P5[1], t5)
    return {"n_rows": len(rows)}


def compare(out_dir: str | Path, expected_dir: str | Path) -> list[dict]:
    """Byte comparison of each regenerated CSV with the published one."""
    out, exp = Path(out_dir), Path(expected_dir)
    res = []
    for sub, names in (("phase_4", OUTPUTS_P4), ("phase_5", OUTPUTS_P5)):
        for n in names:
            a, b = out / sub / n, exp / sub / n
            if not b.exists() and (exp / sub / "analysis" / n).exists():
                b = exp / sub / "analysis" / n   # repository layout: results_v2/phase_5/analysis/
            ha = hashlib.sha256(a.read_bytes()).hexdigest()
            hb = hashlib.sha256(b.read_bytes()).hexdigest() if b.exists() else None
            res.append({"file": f"{sub}/{n}", "identical": ha == hb, "sha256": ha})
    return res


if __name__ == "__main__":
    args = sys.argv[1:]
    exp = None
    if "--expected" in args:
        i = args.index("--expected")
        exp = args[i + 1]
        del args[i:i + 2]
    labels, out_dir = args[0], args[1]
    print(json.dumps(run(labels, out_dir)))
    if exp:
        res = compare(out_dir, exp)
        for r in res:
            print(("identical  " if r["identical"] else "DIFFERENT  ") + r["file"])
        sys.exit(0 if all(r["identical"] for r in res) else 1)
