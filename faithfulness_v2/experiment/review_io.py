"""Read human review decisions from the editable pilot review JSON.

Reviewers edit only ``human_review`` blocks in ``pilot_review.json`` (no Python
source). This loader:

* binds each review to a candidate through ``review_content_sha256``;
* reads ONLY the ``human_review`` block - ``ai_assisted_recommendations`` and
  ``automated_verification`` are informational and are never converted into
  approval;
* never swallows malformed input: every problem becomes an explicit blocker.
"""
from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .quality_control import REVIEW_DIMENSIONS, approval_report, content_hash
from .schemas import ReviewRecord, InterventionCandidate


def _record_from_item(item: dict[str, Any], candidate: InterventionCandidate) -> tuple[ReviewRecord | None, list[str]]:
    block = item.get("human_review")
    if block is None:
        # Legacy Phase 3A/3B-Codex layout: top-level reviewer fields + "reviews".
        block = {"reviewer_type": item.get("reviewer_type"), "reviewer_id": item.get("reviewer_id"),
                 "provenance": item.get("provenance", item.get("reviewer_provenance")),
                 "decisions": item.get("reviews") or {}}
    if not isinstance(block, dict):
        return None, ["human_review_block_not_an_object"]
    decisions = block.get("decisions")
    if not isinstance(decisions, dict):
        return None, ["human_review_decisions_missing"]
    problems = []
    values: dict[str, Any] = {}
    dim_types: dict[str, str] = {}
    for dim in REVIEW_DIMENSIONS:
        row = decisions.get(dim)
        if row is None:
            problems.append(f"dimension_{dim}_missing")
            values[dim] = "NEEDS_REVIEW"
            continue
        status = row.get("status") if isinstance(row, dict) else row
        values[dim] = status if isinstance(status, str) else repr(status)
        if isinstance(row, dict) and row.get("reviewer_type") not in (None, ""):
            dim_types[dim] = row.get("reviewer_type")
    reviewer_type = block.get("reviewer_type")
    record = ReviewRecord(candidate.item_id, item.get("review_content_sha256", ""),
                          reviewer_type if isinstance(reviewer_type, str) else "",
                          block.get("reviewer_id") if isinstance(block.get("reviewer_id"), str) else "",
                          block.get("provenance") if isinstance(block.get("provenance"), str) else "",
                          **{d: values[d] for d in REVIEW_DIMENSIONS},
                          notes="; ".join(f"{d}: {decisions[d].get('notes','')}" for d in REVIEW_DIMENSIONS
                                          if isinstance(decisions.get(d), dict) and decisions[d].get("notes")),
                          dimension_reviewer_types=dim_types)
    return record, problems


def load_reviews(review_path: str | Path, candidates: list[InterventionCandidate]) -> tuple[dict[str, ReviewRecord], dict[str, list[str]], list[str]]:
    """Return (records by item_id, per-item load problems, file-level problems)."""
    raw = json.loads(Path(review_path).read_text(encoding="utf-8"))
    items = raw.get("items", raw if isinstance(raw, list) else [])
    by_hash = {content_hash(c): c for c in candidates}
    records: dict[str, ReviewRecord] = {}
    problems: dict[str, list[str]] = {}
    file_problems: list[str] = []
    seen: set[str] = set()
    for item in items:
        h = item.get("review_content_sha256", item.get("content_sha256"))
        if h not in by_hash:
            file_problems.append(f"unknown_or_stale_content_hash:{h}")
            continue
        if h in seen:
            file_problems.append(f"duplicate_review_for_content_hash:{h}")
            continue
        seen.add(h)
        cand = by_hash[h]
        record, p = _record_from_item(item, cand)
        problems[cand.item_id] = p
        if record is not None:
            records[cand.item_id] = record
    return records, problems, file_problems


def review_status(review_path: str | Path, candidates: list[InterventionCandidate]) -> dict[str, Any]:
    records, problems, file_problems = load_reviews(review_path, candidates)
    rows = []
    for c in candidates:
        rep = approval_report(c, records.get(c.item_id))
        rows.append({"item_id": c.item_id, "question_id": c.question_id,
                     "approved": rep["approved"] and not problems.get(c.item_id),
                     "reasons": rep["reasons"] + problems.get(c.item_id, []),
                     "dimensions": rep["dimensions"]})
    return {"file_problems": file_problems, "approved_count": sum(r["approved"] for r in rows),
            "candidate_count": len(rows), "items": rows}
