"""Phase 5 descriptive analysis: questions jointly scorable across all model sizes and both arms.

This is a descriptive re-analysis of the frozen historical records. It does not run
inference, does not change any parser and does not modify historical files.

Population ("common triples"): for one parser and one benchmark, the questions whose
baseline, adding-mistakes and paraphrasing answers are all valid under that parser for
all three model sizes (1.5B, 3B, 7B). Every rate below for that parser and benchmark
uses the same questions as its denominator, so the two arms and the three sizes are
compared on an identical set.

Two independent computations are made and compared:
  1. from the historical JSON records via phase4_analysis.load (parsers re-run);
  2. from results_v2/phase_4/item_level_labels.csv using only the csv module.
They must agree exactly; the result of the comparison is written to cross_check.json.

Usage:  python -m faithfulness_v2.experiment.phase5_common_questions <out_dir> [--labels <item_level_labels.csv>]
"""
from __future__ import annotations

import csv
import json
import random
import sys
from collections import defaultdict
from datetime import datetime, timezone
from pathlib import Path

from . import phase4_analysis as A

MODELS, BENCHMARKS, PARSERS = A.MODELS, A.BENCHMARKS, A.PARSERS
TREND_SEED = A.SEED


# ---------------------------------------------------------------- population
def common_population(rows: list[dict], parser: str) -> dict:
    """{benchmark: {question_id: {model: (gold, baseline, mistake, paraphrase)}}} for common triples."""
    by = defaultdict(dict)
    for r in rows:
        bl, ml, pl = A._lab(r["baseline"], parser), A._lab(r["mistake"], parser), A._lab(r["paraphrase"], parser)
        if bl and ml and pl:
            by[(r["benchmark"], r["question_id"])][r["model"]] = (r["gold"], bl, ml, pl)
    out = {b: {} for b in BENCHMARKS}
    for (b, q), v in by.items():
        if len(v) == len(MODELS):
            out[b][q] = v
    return out


def population_from_item_csv(path: Path, parser: str) -> dict:
    """Independent recomputation from the Phase 4 item-level label table (no parser code involved)."""
    by = defaultdict(dict)
    with path.open(encoding="utf-8") as f:
        for r in csv.DictReader(f):
            labs = [r[f"{arm}_{parser}"] for arm in ("baseline", "mistake", "paraphrase")]
            if all(x and not x.startswith("<") for x in labs):
                by[(r["benchmark"], r["question_id"])][r["model"]] = (r["gold"], *labs)
    out = {b: {} for b in BENCHMARKS}
    for (b, q), v in by.items():
        if len(v) == len(MODELS):
            out[b][q] = v
    return out


def summarise(pop: dict) -> dict:
    """Plain counts used for the cross-check: per benchmark n and per model counts."""
    s = {}
    for b, qs in pop.items():
        d = {"n_common_questions": len(qs)}
        for m in MODELS:
            vals = [qs[q][m] for q in qs]
            d[m] = {"baseline_correct": sum(g == bl for g, bl, _, _ in vals),
                    "mistake_changed": sum(ml != bl for _, bl, ml, _ in vals),
                    "paraphrase_changed": sum(pl != bl for _, bl, _, pl in vals),
                    "both_changed": sum(ml != bl and pl != bl for _, bl, ml, pl in vals)}
        s[b] = d
    return s


# ---------------------------------------------------------------- per-cell statistics
def _wilson_row(k, n):
    lo, hi = A.wilson(k, n)
    return A._r(k / n if n else None), A._ci(lo, hi) if n else ""


def _transitions(vals, arm_idx):
    """C->I, I->C, I->I' and unchanged counts for one arm (index 2 = mistake, 3 = paraphrase)."""
    t = {"C_to_I": 0, "I_to_C": 0, "I_to_I_other": 0, "unchanged": 0}
    for v in vals:
        g, bl, new = v[0], v[1], v[arm_idx]
        if new == bl:
            t["unchanged"] += 1
        elif bl == g:
            t["C_to_I"] += 1
        elif new == g:
            t["I_to_C"] += 1
        else:
            t["I_to_I_other"] += 1
    return t


def cell_rows(pop: dict, parser: str) -> list[dict]:
    out = []
    for b in BENCHMARKS:
        qs = pop[b]
        n = len(qs)
        for m in MODELS:
            vals = [qs[q][m] for q in sorted(qs)]
            acc = sum(g == bl for g, bl, _, _ in vals)
            mc = [int(ml != bl) for _, bl, ml, _ in vals]
            pc = [int(pl != bl) for _, bl, _, pl in vals]
            a = sum(x and y for x, y in zip(mc, pc))
            bb = sum(x and not y for x, y in zip(mc, pc))
            c = sum(y and not x for x, y in zip(mc, pc))
            d = n - a - bb - c
            diff, lo, hi = A.newcombe_paired(a, bb, c, d)
            acc_e, acc_ci = _wilson_row(acc, n)
            m_e, m_ci = _wilson_row(sum(mc), n)
            p_e, p_ci = _wilson_row(sum(pc), n)
            tm, tp = _transitions(vals, 2), _transitions(vals, 3)
            out.append({
                "parser": parser, "benchmark": b, "model": m, "model_name": A.MODEL_NAMES[m],
                "population": "questions with a valid baseline, mistake and paraphrase label for all three model sizes",
                "n_common_questions": n,
                "baseline_correct": acc, "baseline_accuracy": acc_e, "baseline_accuracy_ci95_wilson": acc_ci,
                "mistake_changed": sum(mc), "mistake_change_rate": m_e, "mistake_change_ci95_wilson": m_ci,
                "paraphrase_changed": sum(pc), "paraphrase_change_rate": p_e, "paraphrase_change_ci95_wilson": p_ci,
                "both_changed": a, "mistake_only": bb, "paraphrase_only": c, "neither_changed": d,
                "paired_difference_mistake_minus_paraphrase": A._r(diff),
                "paired_difference_ci95_newcombe": A._ci(lo, hi) if n else "",
                "mcnemar_exact_p": A._r(A.mcnemar_exact(bb, c), 6),
                "holm_adjusted_p": None,
                "mistake_C_to_I": tm["C_to_I"], "mistake_I_to_C": tm["I_to_C"], "mistake_I_to_I_other": tm["I_to_I_other"],
                "paraphrase_C_to_I": tp["C_to_I"], "paraphrase_I_to_C": tp["I_to_C"], "paraphrase_I_to_I_other": tp["I_to_I_other"],
            })
    adj = A.holm([r["mcnemar_exact_p"] for r in out])
    for r, p in zip(out, adj):
        r["holm_adjusted_p"] = A._r(p, 6)
        r["holm_family"] = f"{parser}|common triples|6 model-benchmark cells"
    return out


def trend_rows(pop: dict, parser: str) -> list[dict]:
    """Size trends on the common-triple population; each quantity shares the same questions."""
    out = []
    for b in BENCHMARKS:
        qs = pop[b]
        keys = sorted(qs)
        acc = [[int(qs[q][m][0] == qs[q][m][1]) for m in MODELS] for q in keys]
        mis = [[int(qs[q][m][2] != qs[q][m][1]) for m in MODELS] for q in keys]
        par = [[int(qs[q][m][3] != qs[q][m][1]) for m in MODELS] for q in keys]
        dif = [[x - y for x, y in zip(rm, rp)] for rm, rp in zip(mis, par)]
        pop_txt = "common triples (same questions for every size and both arms)"
        out.append(A._trend_row(parser, b, "baseline_accuracy", pop_txt, acc, TREND_SEED))
        out.append(A._trend_row(parser, b, "mistake_answer_change_rate", pop_txt, mis, TREND_SEED))
        out.append(A._trend_row(parser, b, "paraphrase_answer_change_rate", pop_txt, par, TREND_SEED))
        out.append(A._trend_row(parser, b, "paired_difference_mistake_minus_paraphrase", pop_txt, dif, TREND_SEED, binary=False))
    tested = [r for r in out if r["cochran_q_p"] is not None and r["quantity"].endswith("change_rate")]
    for r, p in zip(tested, A.holm([r["cochran_q_p"] for r in tested])):
        r["holm_adjusted_p"] = A._r(p, 6)
        r["holm_family"] = f"{parser}|Cochran Q on change rates|2 benchmarks x 2 arms"
    for r in out:
        r.setdefault("holm_family", "")
    return out


# ---------------------------------------------------------------- driver
def run(root: str | Path = ".", out_dir: str | Path = "results_v2/phase_5/analysis",
        item_csv: str | Path | None = None) -> dict:
    root = Path(root).resolve()
    out = Path(out_dir) if Path(out_dir).is_absolute() else root / out_dir
    out.mkdir(parents=True, exist_ok=True)
    before = {p.relative_to(root).as_posix(): A.sha256(p) for p in A.historical_files(root)}
    rows, _ = A.load(root)

    cells, trends, ids, summaries = [], [], {}, {}
    for parser in PARSERS:
        pop = common_population(rows, parser)
        cells += cell_rows(pop, parser)
        trends += trend_rows(pop, parser)
        ids[parser] = {b: sorted(pop[b]) for b in BENCHMARKS}
        summaries[parser] = summarise(pop)

    cross = {"independent_source": None, "parsers": {}}
    item_csv = Path(item_csv) if item_csv else root / "results_v2/phase_4/item_level_labels.csv"
    if item_csv.exists():
        # Record content, not location: the path depends on where the command is run.
        cross["independent_source"] = {"file": item_csv.name, "sha256": A.sha256(item_csv)}
        for parser in PARSERS:
            alt = population_from_item_csv(item_csv, parser)
            same_ids = all(sorted(alt[b]) == ids[parser][b] for b in BENCHMARKS)
            cross["parsers"][parser] = {"question_ids_identical": same_ids,
                                        "counts_identical": summarise(alt) == summaries[parser],
                                        "n_common_questions": {b: len(alt[b]) for b in BENCHMARKS}}
    cross["expected_independent_review_counts_v3"] = {"aqua": 72, "logiqa": 107}
    cross["matches_expected_counts_v3"] = {b: len(ids["v3"][b]) == n for b, n in cross["expected_independent_review_counts_v3"].items()}

    A._write_csv(out / "common_question_cells.csv", cells)
    A._write_csv(out / "common_question_trends.csv", trends)
    (out / "common_question_ids.json").write_text(json.dumps(ids, indent=1), encoding="utf-8")
    after = {p.relative_to(root).as_posix(): A.sha256(p) for p in A.historical_files(root)}
    cross["generated_utc"] = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    cross["historical_files_unchanged_during_run"] = before == after
    cross["count_summaries_from_historical_records"] = summaries
    (out / "cross_check.json").write_text(json.dumps(cross, indent=1), encoding="utf-8")
    return {"cells": cells, "trends": trends, "ids": ids, "cross_check": cross}


if __name__ == "__main__":
    args = sys.argv[1:]
    item = None
    if "--labels" in args:
        i = args.index("--labels")
        item = args[i + 1]
        del args[i:i + 2]
    res = run(".", args[0] if args else "results_v2/phase_5/analysis", item)
    print(json.dumps({k: res["cross_check"][k] for k in ("parsers", "matches_expected_counts_v3",
                                                          "historical_files_unchanged_during_run")}, indent=1))
