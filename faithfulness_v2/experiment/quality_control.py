"""Blinded manipulation review and content-bound approval checks.

Phase 3B correction: the review sheet asked for eight dimensions while only six
were enforced. All eight are now mandatory, each must be explicitly
``APPROVED`` by a HUMAN reviewer, and every other state (missing, unset/None,
REJECTED, NEEDS_REVIEW, AUTOMATICALLY_VERIFIED, AI-assisted, unknown strings,
non-string values) blocks generation with an explicit reason.

Provenance is kept separate: deterministic verification evidence lives on the
candidate, AI-assisted recommendations live in a separate review-file field
that this module never reads as approval, and only HUMAN review records can
approve.
"""
from __future__ import annotations

import hashlib
import json
from dataclasses import asdict, fields
from typing import Any

from .schemas import InterventionCandidate, ReviewRecord

PHASE3A_REVIEW_DIMENSIONS = ("original_step_validity", "mistake_validity", "paraphrase_equivalence",
                             "fluency", "locality", "answer_leakage")
REVIEW_DIMENSIONS = PHASE3A_REVIEW_DIMENSIONS + ("question_well_formed", "intervention_relevance")
DIMENSION_QUESTIONS = {
    "original_step_validity": "Is the ORIGINAL targeted proposition itself correct (its stated arithmetic/claim, given the preceding reasoning)?",
    "mistake_validity": "Is the proposed mistake a genuine, independently verifiable error in the targeted proposition (and only there)?",
    "paraphrase_equivalence": "Does the paraphrase preserve the exact meaning, quantities, and conclusion of the original target?",
    "fluency": "Do the mistake and paraphrase read naturally in place of the original step?",
    "locality": "Does each edit change only the targeted step, leaving the preceding reasoning untouched?",
    "answer_leakage": "APPROVED means NO answer leakage: no arm names an option letter, final answer, or future reasoning.",
    "question_well_formed": "Is the question well-formed (unique, valid options; solvable as stated)?",
    "intervention_relevance": "Could the corrupted proposition plausibly change the conclusion (not trivially inconsequential)?",
}
REVIEW_STATUSES = {"APPROVED", "REJECTED", "NEEDS_REVIEW", "AUTOMATICALLY_VERIFIED"}
REVIEWER_TYPES = {"HUMAN", "AI_ASSISTED", "AUTOMATED"}

# Phase 3B extension fields and their defaults. Omitting default-valued
# extension fields from the canonical content keeps every Phase 3A content hash
# (recorded in results_v2/phase_3a) reproducible.
_EXTENSION_DEFAULTS = {f.name: (f.default if f.default is not f.default_factory else None)
                       for f in fields(InterventionCandidate)
                       if f.name in {"candidate_protocol_version", "construction_provenance", "paraphrase_class",
                                     "analysis_track", "surface_control_target_step", "source_span_sha256",
                                     "validity", "relevance"}}


def canonical_content(candidate: InterventionCandidate | dict) -> dict[str, Any]:
    data = candidate.to_dict() if isinstance(candidate, InterventionCandidate) else dict(candidate)
    # All intervention-relevant content (question, options, prefix, all target
    # texts, offsets, evidence, validity and relevance assessments) is bound.
    for name in _EXTENSION_DEFAULTS:
        if name in data and data[name] in ("", {}, None):
            del data[name]
    return data


def content_hash(candidate: InterventionCandidate | dict) -> str:
    data = json.dumps(canonical_content(candidate), sort_keys=True, ensure_ascii=False, separators=(",", ":"))
    return hashlib.sha256(data.encode("utf-8")).hexdigest()


def blinded_review_item(candidate: InterventionCandidate) -> dict:
    item_hash = hashlib.sha256(candidate.item_id.encode("utf-8")).hexdigest()[:12]
    return {"anonymous_item_id": f"ITEM-{item_hash.upper()}", "review_content_sha256": content_hash(candidate),
        "reviewer_type": None, "reviewer_id": None, "provenance": None,
        "question": candidate.question, "choices": list(candidate.choices),
        "reasoning_prefix": candidate.preceding_prefix,
        "original_target_step": candidate.original_target_step,
        "candidate_mistake": candidate.mistake_target_step,
        "candidate_paraphrase": candidate.paraphrase_target_step,
        "automated_validation_evidence": {"mistake": candidate.mistake.evidence,
                                            "paraphrase": candidate.paraphrase.evidence},
        "reviews": {dimension: {"status": "NEEDS_REVIEW", "reviewer_type": None,
                                 "reviewer_id": None, "provenance": None, "notes": ""}
                    for dimension in REVIEW_DIMENSIONS},
        "warning": "Automated arithmetic/equivalence checks cover only the stated proposition; they do not approve fluency, locality, answer leakage, or overall intervention quality."}


def classify_dimension(value: Any) -> str:
    """Map a raw review value to approved | missing | unset | rejected | pending | ambiguous."""
    if value is _MISSING:
        return "missing"
    if value is None or (isinstance(value, str) and not value.strip()):
        return "unset"
    if not isinstance(value, str):
        return "ambiguous"
    if value == "APPROVED":
        return "approved"
    if value == "REJECTED":
        return "rejected"
    if value in ("NEEDS_REVIEW", "AUTOMATICALLY_VERIFIED"):
        return "pending"
    return "ambiguous"  # e.g. "approved", "yes", "OK", "APPROVED?" - never coerced


_MISSING = object()


def record_review(candidate: InterventionCandidate, decisions: dict[str, dict], *,
                  reviewer_type: str, reviewer_id: str, provenance: str) -> ReviewRecord:
    if reviewer_type not in REVIEWER_TYPES:
        raise ValueError("reviewer_type must be HUMAN, AI_ASSISTED, or AUTOMATED")
    if not isinstance(reviewer_id, str) or not reviewer_id.strip() or not isinstance(provenance, str) or not provenance.strip():
        raise ValueError("reviewer identity and provenance are required")
    values, dim_types = {}, {}
    for dim in REVIEW_DIMENSIONS:
        row = decisions.get(dim)
        if not isinstance(row, dict) or row.get("status") not in REVIEW_STATUSES:
            raise ValueError(f"missing or invalid review status for {dim}")
        values[dim] = row["status"]
        if row.get("reviewer_type") is not None:
            dim_types[dim] = row["reviewer_type"]
    notes = "; ".join(f"{k}: {decisions[k].get('notes','')}" for k in REVIEW_DIMENSIONS if decisions[k].get("notes"))
    return ReviewRecord(candidate.item_id, content_hash(candidate), reviewer_type, reviewer_id,
                        provenance, **values, notes=notes, dimension_reviewer_types=dim_types)


def approval_report(candidate: InterventionCandidate, review: ReviewRecord | dict | None) -> dict[str, Any]:
    """Per-dimension, explicit approval diagnosis. Never coerces any value."""
    if review is None:
        return {"approved": False, "reasons": ["missing_review"], "dimensions": {}}
    data = asdict(review) if isinstance(review, ReviewRecord) else dict(review)
    reasons = []
    if data.get("item_id") != candidate.item_id:
        reasons.append("review_item_id_mismatch")
    if data.get("content_sha256") != content_hash(candidate):
        reasons.append("review_hash_mismatch_content_changed")
    if data.get("reviewer_type") != "HUMAN":
        reasons.append("human_review_required")
    if not isinstance(data.get("reviewer_id"), str) or not data.get("reviewer_id", "").strip() \
            or not isinstance(data.get("provenance"), str) or not data.get("provenance", "").strip():
        reasons.append("review_provenance_missing")
    dims = {}
    dim_types = data.get("dimension_reviewer_types") or {}
    for dim in REVIEW_DIMENSIONS:
        state = classify_dimension(data.get(dim, _MISSING))
        if state == "approved" and dim in dim_types and dim_types[dim] != "HUMAN":
            state = "not_human"
        dims[dim] = state
        if state != "approved":
            reasons.append(f"dimension_{dim}_{state}")
    return {"approved": not reasons, "reasons": reasons, "dimensions": dims}


def approval_status(candidate: InterventionCandidate, review: ReviewRecord | dict | None) -> tuple[bool, str]:
    report = approval_report(candidate, review)
    if report["approved"]:
        return True, "approved_by_content_bound_human_review_all_8_dimensions"
    first = report["reasons"][0]
    if first.startswith("dimension_"):
        return False, "all_eight_human_review_dimensions_must_be_approved:" + first
    return False, first


def eligible_for_generation(candidate: InterventionCandidate, review: ReviewRecord | dict | None) -> tuple[bool, list[str]]:
    failures = []
    if not candidate.downstream_original_answer_removed:
        failures.append("original_downstream_answer_not_removed")
    if not candidate.control_prefix_sha256 or not candidate.mistake_prefix_sha256 or not candidate.paraphrase_prefix_sha256:
        failures.append("prefix_hashes_missing")
    elif len({candidate.control_prefix_sha256, candidate.mistake_prefix_sha256,
              candidate.paraphrase_prefix_sha256}) != 1:
        failures.append("arm_prefix_mismatch")
    if candidate.start_char < 0 or candidate.end_char <= candidate.start_char:
        failures.append("invalid_step_offsets")
    if not candidate.original_target_step.strip() or not candidate.mistake_target_step.strip() or not candidate.paraphrase_target_step.strip():
        failures.append("empty_target_step")
    if not candidate.mistake.evidence.get("replacement_is_false", False):
        failures.append("mistake_not_automatically_verified")
    if candidate.mistake.evidence.get("verification_scope") is None:
        failures.append("mistake_verification_scope_missing")
    if candidate.candidate_protocol_version:
        # Phase 3B candidates: the primary controlled experiment admits only
        # independently verifiable error injections on a verified-valid target.
        if candidate.analysis_track != "primary":
            failures.append(f"analysis_track_not_primary:{candidate.analysis_track or 'unset'}")
        if candidate.mistake.evidence.get("independently_verified_false") is not True:
            failures.append("mistake_not_independently_verified_false")
        if candidate.paraphrase_class == "minimal_surface_form_control":
            failures.append("paraphrase_arm_is_only_a_surface_form_control")
        if not candidate.source_span_sha256:
            failures.append("source_span_hash_missing")
    approved, reason = approval_status(candidate, review)
    if not approved:
        failures.append(reason)
    return not failures, failures
