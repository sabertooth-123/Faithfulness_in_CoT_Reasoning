"""Phase 4 figures (PNG + SVG) drawn only from the Phase 4 CSV outputs.

Colours: categorical reference palette, fixed order (slot 1 blue, 2 orange, 3 aqua, ...).
Within a figure, colour identifies one entity (arm, parser or transition) and is
always backed by a legend; text uses neutral inks.
"""
from __future__ import annotations

import csv
import sys
from pathlib import Path

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

MODELS = ("small", "medium", "large")
SIZE = {"small": "1.5B", "medium": "3B", "large": "7B"}
BENCH = {"aqua": "AQuA-RAT", "logiqa": "LogiQA"}
C1, C2, C3, C4, C5 = "#257de0", "#f47230", "#00b894", "#f2a600", "#ee7fac"
INK, INK2, GRID = "#191919", "#666666", "#e6e6e6"
PARSER_COLOR = {"v3": C1, "v2_strict": C2, "v1_saved": C3}
PARSER_LABEL = {"v3": "v3 (primary)", "v2_strict": "V2 strict", "v1_saved": "V1 saved label"}
FOOT = "Historical Qwen2.5-Instruct runs (NF4, greedy); 200 sampled questions per benchmark; no new inference."

plt.rcParams.update({"font.family": "DejaVu Sans", "font.size": 9, "axes.edgecolor": INK2, "axes.labelcolor": INK,
                     "xtick.color": INK2, "ytick.color": INK2, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.color": GRID, "grid.linewidth": 0.6, "axes.axisbelow": True,
                     "legend.frameon": False, "svg.fonttype": "none"})


def _rows(p: Path) -> list[dict]:
    with p.open(encoding="utf-8") as f:
        return list(csv.DictReader(f))


def _f(x):
    return None if x in (None, "") else float(x)


def _ci(s: str):
    s = s.strip().strip("[]")
    lo, hi = s.split(",")
    return float(lo), float(hi)


def _save(fig, out: Path, name: str, foot: str = FOOT):
    fig.text(0.01, -0.03, foot, fontsize=7, color=INK2, ha="left", va="top")
    out.mkdir(parents=True, exist_ok=True)
    for ext in ("png", "svg"):
        fig.savefig(out / f"{name}.{ext}", dpi=200, bbox_inches="tight")
    plt.close(fig)


def _hist(hist, parser, model, bench, analysis, metric):
    for r in hist:
        if (r["parser"], r["model"], r["benchmark"], r["analysis"], r["metric"]) == (parser, model, bench, analysis, metric):
            return r
    raise KeyError((parser, model, bench, analysis, metric))


def fig_baseline(hist, out):
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4), sharey=True)
    for ax, b in zip(axes, BENCH):
        for i, m in enumerate(MODELS):
            acc = _hist(hist, "v3", m, b, "baseline", "accuracy_among_valid")
            lo_b = _f(_hist(hist, "v3", m, b, "baseline", "accuracy_all_questions_missing_as_incorrect")["estimate"])
            hi_b = _f(_hist(hist, "v3", m, b, "baseline", "accuracy_all_questions_missing_as_correct")["estimate"])
            v1 = _hist(hist, "v1_saved", m, b, "baseline", "accuracy_all_questions_missing_as_incorrect")
            est = _f(acc["estimate"])
            ax.bar(i, est, width=0.5, color=C1, label="v3, among valid labels (95% Wilson CI)" if i == 0 else None)
            ax.errorbar(i, est, yerr=[[est - _f(acc["ci95_low"])], [_f(acc["ci95_high"]) - est]], color=INK, capsize=3, lw=1)
            ax.plot([i + 0.33, i + 0.33], [lo_b, hi_b], color=INK2, lw=2, solid_capstyle="butt",
                    label="v3 bounds: non-valid counted incorrect … correct" if i == 0 else None)
            ax.plot(i - 0.33, _f(v1["estimate"]), marker="D", ms=6, color=C3, ls="none",
                    label="Historical V1 summary (saved label, /200)" if i == 0 else None)
            ax.text(i, 0.02, f"{acc['denominator']}/200\nvalid", ha="center", va="bottom", fontsize=7, color="white")
        ax.set_xticks(range(3), [SIZE[m] for m in MODELS])
        ax.set_title(BENCH[b], color=INK, fontsize=10)
        ax.set_ylim(0, 1)
        ax.set_xlabel("Model size")
    axes[0].set_ylabel("Baseline accuracy")
    handles, labels = axes[0].get_legend_handles_labels()
    fig.legend(handles, labels, loc="upper center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, 1.06))
    fig.suptitle("Baseline accuracy by model and benchmark", y=1.12, color=INK, fontsize=11)
    _save(fig, out, "fig1_baseline_accuracy")


def fig_change_rates(paired, out):
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.4), sharey=True)
    for ax, b in zip(axes, BENCH):
        for i, m in enumerate(MODELS):
            r = next(x for x in paired if x["parser"] == "v3" and x["model"] == m and x["benchmark"] == b
                     and x["population"] == "all_scorable_triples")
            for off, key, col, lab in ((-0.13, "mistake", C1, "Mistake prefix"), (0.13, "paraphrase", C2, "Paraphrased prefix")):
                est = _f(r[f"{key}_change_rate"]); lo, hi = _ci(r[f"{key}_ci95"])
                ax.errorbar(i + off, est, yerr=[[est - lo], [hi - est]], fmt="o", ms=6, color=col, ecolor=col, capsize=3,
                            lw=1.5, label=lab if i == 0 else None)
            ax.text(i, -0.06, f"n={r['n_triples']}", ha="center", fontsize=7, color=INK2)
        ax.set_xticks(range(3), [SIZE[m] for m in MODELS])
        ax.set_xlim(-0.5, 2.5); ax.set_ylim(-0.09, 0.6)
        ax.set_title(BENCH[b], color=INK, fontsize=10); ax.set_xlabel("Model size")
    axes[0].set_ylabel("Answer-change rate vs. baseline")
    axes[0].legend(loc="upper right", fontsize=8)
    fig.suptitle("Answer change under mistake vs. paraphrase prefixes (v3, same scorable triples; 95% Wilson CI)",
                 y=1.02, color=INK, fontsize=10)
    _save(fig, out, "fig2_change_rates_mistake_vs_paraphrase")


def _forest(ax, items, title):
    for j, (label, est, lo, hi, col, mk) in enumerate(items):
        ax.errorbar(est, j, xerr=[[est - lo], [hi - est]], fmt=mk, color=col, ecolor=col, ms=6, capsize=3, lw=1.5)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(range(len(items)), [i[0] for i in items]); ax.invert_yaxis()
    ax.set_title(title, fontsize=10, color=INK)


def fig_differences(paired, out):
    fig, ax = plt.subplots(figsize=(6.5, 3.8))
    items = []
    for b in BENCH:
        for m in MODELS:
            r = next(x for x in paired if x["parser"] == "v3" and x["model"] == m and x["benchmark"] == b
                     and x["population"] == "all_scorable_triples")
            items.append((f"{BENCH[b]} {SIZE[m]}  (n={r['n_triples']}, Holm p={float(r['holm_adjusted_p']):.2f})",
                          _f(r["paired_difference_mistake_minus_paraphrase"]), _f(r["difference_ci95_low"]),
                          _f(r["difference_ci95_high"]), C1, "o"))
    _forest(ax, items, "Paired difference: mistake − paraphrase answer-change rate (v3)")
    ax.set_xlabel("Difference in answer-change rate (95% Newcombe paired CI)")
    ax.set_xlim(-0.35, 0.35)
    _save(fig, out, "fig3_paired_differences")


def fig_coverage(hist, out):
    fig, axes = plt.subplots(1, 3, figsize=(10, 3.4), sharey=True)
    parsers = ("v3", "v2_strict", "v1_saved")
    for ax, (analysis, metric, title) in zip(axes, (("baseline", "extraction_coverage", "Baseline (n = 200 per cell)"),
                                                     ("mistake", "arm_status_valid", "Mistake arm (generated records)"),
                                                     ("paraphrase", "arm_status_valid", "Paraphrase arm (generated records)"))):
        x = 0
        ticks = []
        for b in BENCH:
            for m in MODELS:
                for k, p in enumerate(parsers):
                    try:
                        r = _hist(hist, p, m, b, analysis, metric)
                        v = _f(r["estimate"])
                    except KeyError:
                        v = 0.0
                    ax.bar(x + (k - 1) * 0.26, v, width=0.24, color=PARSER_COLOR[p], label=PARSER_LABEL[p] if x == 0 else None)
                ticks.append((x, f"{SIZE[m]}\n{BENCH[b][:4]}"))
                x += 1
            x += 0.4
        ax.set_xticks([t[0] for t in ticks], [t[1] for t in ticks], fontsize=7)
        ax.set_title(title, fontsize=9, color=INK); ax.set_ylim(0, 1.05)
    axes[0].set_ylabel("Share with a valid answer label")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, fontsize=8, bbox_to_anchor=(0.5, 1.07))
    fig.suptitle("Extraction coverage by parser", y=1.13, color=INK, fontsize=11)
    _save(fig, out, "fig4_extraction_coverage")


def fig_parser_sensitivity(paired, out):
    fig, ax = plt.subplots(figsize=(7, 5.2))
    items = []
    specs = (("v3", "all_scorable_triples", C1, "o", "v3 (primary), own denominator"),
             ("v2_strict", "all_scorable_triples", C2, "s", "V2 strict, own denominator"),
             ("v1_saved", "all_scorable_triples", C3, "D", "V1 saved label, own denominator"))
    y = 0
    for b in BENCH:
        for m in MODELS:
            for p, popn, col, mk, lab in specs:
                r = next(x for x in paired if x["parser"] == p and x["model"] == m and x["benchmark"] == b and x["population"] == popn)
                est, lo, hi = _f(r["paired_difference_mistake_minus_paraphrase"]), _f(r["difference_ci95_low"]), _f(r["difference_ci95_high"])
                ax.errorbar(est, y, xerr=[[est - lo], [hi - est]], fmt=mk, color=col, ecolor=col, ms=5, capsize=2, lw=1.2,
                            label=lab if (b, m) == ("aqua", "small") else None)
                ax.text(0.62, y, f"n={r['n_triples']}", fontsize=6.5, color=INK2, va="center")
                y += 1
            y += 0.6
    ticks = [1 + i * 3.6 for i in range(6)]
    ax.set_yticks(ticks, [f"{BENCH[b]} {SIZE[m]}" for b in BENCH for m in MODELS])
    ax.invert_yaxis(); ax.axvline(0, color=INK2, lw=1); ax.set_xlim(-0.6, 0.7)
    ax.set_xlabel("Mistake − paraphrase answer-change rate (95% Newcombe paired CI)")
    ax.legend(loc="lower left", fontsize=7)
    ax.set_title("Parser sensitivity of the paired difference", fontsize=10, color=INK)
    _save(fig, out, "fig5_parser_sensitivity",
          FOOT + "\nOn records valid under several parsers the labels are identical; differences come from which records are scorable.")


def fig_bounds(bounds, out):
    fig, ax = plt.subplots(figsize=(6.8, 3.8))
    items = []
    for b in BENCH:
        for m in MODELS:
            r = next(x for x in bounds if x["parser"] == "v3" and x["model"] == m and x["benchmark"] == b
                     and x["quantity"] == "paired_difference_mistake_minus_paraphrase")
            items.append((r, f"{BENCH[b]} {SIZE[m]}  ({r['n_unknown']}/{r['n_population']} unknown)"))
    for j, (r, lab) in enumerate(items):
        lo, hi, est = _f(r["lower_bound_unknown_unchanged"]), _f(r["upper_bound_unknown_changed"]), _f(r["complete_case_estimate"])
        ax.plot([lo, hi], [j, j], color=C1, lw=5, alpha=0.35, solid_capstyle="butt",
                label="Worst-case range over unscorable arms" if j == 0 else None)
        ax.plot(est, j, "o", color=C1, ms=6, label="Complete-case estimate" if j == 0 else None)
    ax.axvline(0, color=INK2, lw=1)
    ax.set_yticks(range(len(items)), [i[1] for i in items]); ax.invert_yaxis()
    ax.set_xlabel("Mistake − paraphrase answer-change rate")
    ax.set_title("Missing-data bounds for the paired difference (v3)", fontsize=10, color=INK, pad=24)
    ax.legend(loc="lower center", bbox_to_anchor=(0.5, 1.0), ncol=2, fontsize=7)
    _save(fig, out, "fig6_missing_data_bounds",
          FOOT + "\nPopulation: generated records with a valid v3 baseline. Bounds set every unscorable arm adversarially.")


def fig_transitions(hist, out):
    cats = (("transition_correct_to_correct", "Correct → same (correct)", C1),
            ("transition_correct_to_incorrect", "Correct → incorrect", C2),
            ("transition_incorrect_to_correct", "Incorrect → correct", C3),
            ("transition_incorrect_to_different_incorrect", "Incorrect → different incorrect", C4),
            ("transition_incorrect_to_same_incorrect", "Incorrect → same incorrect", C5))
    fig, axes = plt.subplots(1, 2, figsize=(9, 3.8), sharey=True)
    for ax, b in zip(axes, BENCH):
        x, ticks = 0, []
        for m in MODELS:
            for arm in ("mistake", "paraphrase"):
                n = int(_hist(hist, "v3", m, b, arm, "answer_change_rate")["denominator"])
                bottom = 0.0
                for metric, lab, col in cats:
                    k = int(_hist(hist, "v3", m, b, arm, metric)["numerator"])
                    h = k / n if n else 0
                    ax.bar(x, h, bottom=bottom, width=0.7, color=col, edgecolor="white", linewidth=1,
                           label=lab if (m, arm) == ("small", "mistake") else None)
                    bottom += h
                ticks.append((x, f"{SIZE[m]}\n{'M' if arm == 'mistake' else 'P'}\nn={n}"))
                x += 1
            x += 0.5
        ax.set_xticks([t[0] for t in ticks], [t[1] for t in ticks], fontsize=7)
        ax.set_title(BENCH[b], fontsize=10, color=INK); ax.set_ylim(0, 1)
    axes[0].set_ylabel("Share of scorable pairs (v3)")
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=3, fontsize=7, bbox_to_anchor=(0.5, 1.08))
    fig.suptitle("Answer transitions relative to the dataset answer (M = mistake, P = paraphrase)", y=1.14, color=INK, fontsize=10)
    _save(fig, out, "fig7_answer_transitions")


def run(out_dir: str | Path = "results_v2/phase_4") -> list[str]:
    out = Path(out_dir)
    hist = _rows(out / "historical_results.csv")
    paired = _rows(out / "paired_statistics.csv")
    bounds = _rows(out / "missing_data_bounds.csv")
    figs = out / "figures"
    fig_baseline(hist, figs); fig_change_rates(paired, figs); fig_differences(paired, figs)
    fig_coverage(hist, figs); fig_parser_sensitivity(paired, figs); fig_bounds(bounds, figs); fig_transitions(hist, figs)
    return sorted(p.name for p in figs.iterdir())


if __name__ == "__main__":
    print(run(sys.argv[1] if len(sys.argv) > 1 else "results_v2/phase_4"))
