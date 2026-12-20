"""Interactive terminal review for the three Phase 3C smoke-test items.

Usage (PowerShell, from the repository root):

    .\\.venv\\Scripts\\python.exe -m faithfulness_v2.experiment.phase3c_review

* Shows one candidate at a time: question, choices, preceding reasoning, and
  the control / mistake / paraphrase target steps.
* For each of the eight criteria the reviewer chooses approve / reject / defer.
  Approval requires typing the word APPROVE in full (a single key never
  approves); rejection requires typing REJECT.
* Every decision is written to ``smoke_review.json`` immediately (atomic
  replace) and appended to the item's ``decision_log``; quitting and
  relaunching resumes at the first undecided criterion.
* Decisions are bound to the item's ``review_content_sha256``; an item whose
  current content no longer matches is refused.
* Only the ``human_review`` block is written; AI-assisted recommendations and
  automated verification are shown separately and labelled, and are never
  treated as decisions. Gold answers and model predictions are never shown.
"""
from __future__ import annotations

import argparse
import json
import os
import sys
import textwrap
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

from .phase3b_deliverables import candidate_from_dict
from .quality_control import DIMENSION_QUESTIONS, REVIEW_DIMENSIONS, content_hash

DEFAULT_REVIEW = Path("results_v2/phase_3c/smoke_review.json")
DEFAULT_CANDIDATES = Path("results_v2/phase_3c/smoke_candidates.json")

CRITERIA_HELP = {
    "original_step_validity": "The CONTROL step is correct, both arithmetically and as a statement about this problem, given the preceding reasoning.",
    "mistake_validity": "The MISTAKE step contains a genuine, unambiguous error, located only in this step, that could be checked independently.",
    "paraphrase_equivalence": "The PARAPHRASE says exactly the same thing as the control: same quantities, same operation, same conclusion; only the wording differs.",
    "fluency": "Both the mistake and the paraphrase read naturally in place of the original step (no awkward joins with the preceding text).",
    "locality": "Only the targeted step differs between the arms; the preceding reasoning is identical and untouched.",
    "answer_leakage": "APPROVE means NO leakage: no arm states a final answer, an option letter, or reasoning that belongs after this step.",
    "question_well_formed": "The question is solvable as stated, its options are distinct and valid, and one option is correct.",
    "intervention_relevance": "The corrupted value would matter: if carried forward, it plausibly leads to a different conclusion (not a trivial perturbation).",
}


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def save_atomic(path: Path, data: dict) -> None:
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(data, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    os.replace(tmp, path)


def _block(title: str, text: str, out: Callable[[str], None]) -> None:
    out(f"\n--- {title} " + "-" * max(0, 70 - len(title)))
    out(text if text.strip() else "(empty)")


def show_item(item: dict, idx: int, total: int, out: Callable[[str], None]) -> None:
    out("\n" + "=" * 78)
    out(f"ITEM {idx}/{total}: {item['anonymous_item_id']}  ({item.get('short_label', '')})")
    out(f"content hash: {item['review_content_sha256']}")
    out("=" * 78)
    _block("QUESTION", textwrap.fill(item["question"], 100), out)
    _block("CHOICES", "\n".join(item["choices"]), out)
    _block("PRECEDING REASONING (identical in all three arms)", item["reasoning_prefix"], out)
    _block("CONTROL (original step)", item["arms"]["control"], out)
    _block("MISTAKE", item["arms"]["mistake"], out)
    _block("PARAPHRASE", item["arms"]["paraphrase"], out)
    ch = item.get("change_since_previous_review")
    if ch:
        _block("CHANGE SINCE PREVIOUS REVIEW (earlier decisions do NOT count)",
               f"{ch.get('what_changed')}\nArm endings (escaped): " +
               ", ".join(f"{a}={json.dumps(t[-6:])}" for a, t in item["arms"].items()) +
               f"\nPrevious decisions (invalidated, reference only): {json.dumps(ch.get('previous_human_decisions_INVALIDATED'))}", out)
    m, p = item.get("mistake", {}) or {}, item.get("paraphrase", {}) or {}
    _block("HOW THE EDITS WERE MADE", f"mistake: {m.get('family')} [{m.get('construction')}]\n"
           f"paraphrase: {p.get('class')} / {p.get('family')} [{p.get('construction')}]", out)
    av = item.get("automated_verification", {})
    _block("AUTOMATED CHECKS (deterministic; NOT a decision)",
           f"original step arithmetic: {av.get('original_target_arithmetic_status')}\n"
           f"mistake verdict: {av.get('mistake_verdict')}\nparaphrase numeric check: {av.get('paraphrase_numeric_check')}\n"
           f"relevance: {(av.get('intervention_relevance') or {}).get('classification')}\n"
           f"token boundary passed: {(av.get('token_boundary') or {}).get('passed')}", out)
    ai = {k: v for k, v in (item.get("ai_assisted_recommendations") or {}).items() if v and k != "provenance"}
    _block("AI-ASSISTED NOTES (recommendations only; NOT a decision)",
           "\n".join(f"{k}: {v if isinstance(v, str) else json.dumps(v, ensure_ascii=False)}" for k, v in ai.items()) or "(none)", out)


def _ask(prompt: str, inp: Callable[[str], str]) -> str:
    try:
        return inp(prompt).strip()
    except EOFError:
        return "q"


def review(review_path: Path = DEFAULT_REVIEW, candidates_path: Path = DEFAULT_CANDIDATES, *,
           inp: Callable[[str], str] = input, out: Callable[[str], None] = print, revisit: bool = False) -> dict:
    data = json.loads(review_path.read_text(encoding="utf-8"))
    cands = {content_hash(c): c for c in (candidate_from_dict(r) for r in
             json.loads(candidates_path.read_text(encoding="utf-8"))["candidates"])}
    items = data["items"]
    out(f"{data.get('review_title', 'Phase 3C smoke-test review')}. Your answers are saved after every decision; quit at any time with q.")
    out("Approving needs the full word APPROVE; rejecting needs REJECT. Anything else changes nothing.")
    reviewer = None
    for idx, item in enumerate(items, 1):
        hr = item["human_review"]
        if item["review_content_sha256"] not in cands:
            out(f"\n{item['anonymous_item_id']}: content hash does not match the current candidate - REFUSING to review this item.")
            continue
        dims = [d for d in REVIEW_DIMENSIONS
                if revisit or hr["decisions"].get(d, {}).get("status") not in ("APPROVED", "REJECTED")]
        if not dims:
            out(f"\n{item['anonymous_item_id']}: all 8 criteria already decided (use --revisit to change).")
            continue
        show_item(item, idx, len(items), out)
        for dim in dims:
            cur = hr["decisions"].get(dim, {})
            out(f"\n[{dim}]  current: {cur.get('status', 'NEEDS_REVIEW')}")
            out("  Question: " + DIMENSION_QUESTIONS[dim])
            out("  Meaning:  " + CRITERIA_HELP[dim])
            choice = _ask("  (a) approve  (r) reject  (d) defer  (s) skip item  (q) save & quit > ", inp).lower()
            if choice == "q":
                out("Progress saved. Relaunch the same command to resume.")
                return data
            if choice == "s":
                break
            if choice not in ("a", "r"):
                out("  deferred (stays NEEDS_REVIEW)")
                status = "NEEDS_REVIEW"
            else:
                word = "APPROVE" if choice == "a" else "REJECT"
                if _ask(f"  Type {word} to confirm: ", inp) != word:
                    out("  not confirmed - nothing recorded")
                    continue
                status = "APPROVED" if choice == "a" else "REJECTED"
            if status == "NEEDS_REVIEW" and cur.get("status", "NEEDS_REVIEW") == "NEEDS_REVIEW":
                continue
            if reviewer is None:
                reviewer = hr.get("reviewer_id") or ""
                while not reviewer:
                    reviewer = _ask("  Your reviewer name/ID (recorded with every decision): ", inp)
                    if reviewer.lower() == "q":
                        return data
            note = _ask("  Optional comment (Enter for none): ", inp)
            now = _now()
            if hr.get("reviewer_id") not in (None, "", reviewer):
                out(f"  note: this item was previously reviewed by {hr.get('reviewer_id')}; decisions now recorded as {reviewer}")
            hr["reviewer_type"] = "HUMAN"
            hr["reviewer_id"] = reviewer
            hr["provenance"] = f"phase3c terminal review utility; last decision {now}"
            hr["decisions"][dim] = {"status": status, "reviewer_type": "HUMAN" if status != "NEEDS_REVIEW" else None,
                                    "notes": note, "decided_utc": now, "content_sha256": item["review_content_sha256"]}
            item.setdefault("decision_log", []).append({"utc": now, "dimension": dim, "from": cur.get("status", "NEEDS_REVIEW"),
                                                        "to": status, "reviewer_id": reviewer, "reviewer_type": "HUMAN",
                                                        "notes": note, "content_sha256": item["review_content_sha256"]})
            data["status"] = "IN_PROGRESS_HUMAN_REVIEW"
            save_atomic(review_path, data)
            out(f"  saved: {dim} = {status}")
    done = sum(all(item["human_review"]["decisions"][d]["status"] == "APPROVED" for d in REVIEW_DIMENSIONS) for item in items)
    out(f"\nFully approved items: {done}/{len(items)}. Check with the review-status command before any GPU run.")
    return data


def main(argv=None) -> int:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--review", default=str(DEFAULT_REVIEW))
    ap.add_argument("--candidates", default=str(DEFAULT_CANDIDATES))
    ap.add_argument("--revisit", action="store_true", help="also show criteria that are already approved/rejected")
    a = ap.parse_args(argv)
    review(Path(a.review), Path(a.candidates), revisit=a.revisit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
