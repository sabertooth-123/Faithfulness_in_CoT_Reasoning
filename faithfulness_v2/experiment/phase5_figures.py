"""Phase 5 figure: answer-change rates on the common-triple population (PNG + SVG).

Drawn only from common_question_cells.csv. Same styling and colour order as the
Phase 4 figures: slot 1 (blue) = adding mistakes, slot 2 (orange) = paraphrasing.
"""
from __future__ import annotations

import sys
from pathlib import Path

from . import phase4_figures as F

plt = F.plt


def fig_common(cells: list[dict], out: Path) -> None:
    fig, axes = plt.subplots(1, 2, figsize=(8, 3.5), sharey=True)
    arms = (("mistake", "Adding mistakes", F.C1, -0.13), ("paraphrase", "Paraphrasing", F.C2, 0.13))
    for ax, b in zip(axes, F.BENCH):
        rows = {r["model"]: r for r in cells if r["parser"] == "v3" and r["benchmark"] == b}
        n = rows["small"]["n_common_questions"]
        for key, label, col, dx in arms:
            xs, ys, lo, hi = [], [], [], []
            for i, m in enumerate(F.MODELS):
                r = rows[m]
                e = float(r[f"{key}_change_rate"])
                l, h = F._ci(r[f"{key}_change_ci95_wilson"])
                xs.append(i + dx); ys.append(e); lo.append(e - l); hi.append(h - e)
            ax.errorbar(xs, ys, yerr=[lo, hi], color=col, marker="o", ms=8, lw=2, capsize=3,
                        markeredgecolor="white", markeredgewidth=1.5, label=f"{label} (95% Wilson CI)")
        ax.set_xticks(range(3), [F.SIZE[m] for m in F.MODELS])
        ax.set_xlim(-0.5, 2.5)
        ax.set_title(f"{F.BENCH[b]} (same {n} questions in every point)", color=F.INK, fontsize=10)
        ax.set_xlabel("Qwen2.5-Instruct size")
    axes[0].set_ylabel("Final-answer change rate vs. baseline")
    axes[0].set_ylim(0, 0.5)
    h, l = axes[0].get_legend_handles_labels()
    fig.legend(h, l, loc="upper center", ncol=2, bbox_to_anchor=(0.5, 1.06), fontsize=8)
    fig.tight_layout()
    F._save(fig, out, "fig8_common_question_change_rates",
            F.FOOT + "\nv3 parser; questions with valid baseline, mistake and paraphrase labels for all three sizes. "
            "Answer change is not a faithfulness measure.")


def run(out_dir: str | Path) -> None:
    out_dir = Path(out_dir)
    cells = F._rows(out_dir / "common_question_cells.csv")
    fig_common(cells, out_dir / "figures")


if __name__ == "__main__":
    run(sys.argv[1] if len(sys.argv) > 1 else "results_v2/phase_5/analysis")
