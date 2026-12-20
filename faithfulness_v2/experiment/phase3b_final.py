"""Phase 3B final: corrected candidate construction, classification and selection.

Pipeline (all CPU, no model weights):

1. Every historical Qwen2.5-1.5B AQuA trace is examined in the fixed replacement
   order ``sha256("phase3b|42|aqua|<qid>")`` (the order Codex's partial Phase
   3B already used; recorded in the protocol amendment).
2. The trace is segmented (offset-preserving). Steps are *arithmetic-verifiable
   targets* when they are non-final, contain no answer declaration, have
   balanced delimiters, and ``context_validation`` verifies at least one
   explicit relation. One step is chosen by ``stable_selection_seed``; the
   choice never uses the gold answer, saved prediction, or any outcome.
3. The prefix is the exact source text before the step (no whitespace
   stripping - the Phase 3A builder's ``rstrip`` silently glued prefix and
   target together, e.g. ``gives us:P(B) = ...``).
4. Edits come from (a) deterministic families or (b) the versioned AI-assisted
   candidate-edit manifest; manifest entries are bound to the exact source
   span hash and rejected on mismatch.
5. Separate fields record baseline-answer correctness (audit only, never used
   for selection and never shown to reviewers), original target validity,
   preceding-reasoning validity, mistake validity, paraphrase equivalence,
   intervention relevance and question quality.
6. Tracks: ``primary`` (independently verifiable error on a verified target,
   semantic paraphrase, consequential), ``exploratory`` (e.g. the original
   target is already wrong), or excluded with explicit reasons.
"""
from __future__ import annotations

import hashlib
import json
import re
from dataclasses import replace
from pathlib import Path
from typing import Any

from .context_validation import validate_target_in_context, verify_mistake, verify_paraphrase_numeric, analyze_trace
from .intervention_families import (automatic_mistakes, automatic_paraphrases, MISTAKE_FAMILY_DESCRIPTIONS,
                                    PARAPHRASE_CLASSES)
from .phase3b_prep import question_quality
from .relevance import assess_relevance, blinded_relevance_summary
from .sampling import sha256_file
from .schemas import EditEvidence, InterventionCandidate
from .step_selection import segment_reasoning, stable_selection_seed

CANDIDATE_PROTOCOL_VERSION = "phase3b-final-candidates-v1"
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
SEED = 42
_ANSWER_DECL = re.compile(r"(?i)\bfinal\s+answer\b|\b(?:the\s+)?(?:correct\s+)?answer\s+is\b|\b(?:option|choice)\s+\(?[A-E]\)?(?![a-z])|\bclosest\s+(?:answer|option|choice)\b")
_FINAL_MARK = re.compile(r"(?im)^\s*(?:[*_]{1,3}\s*)?final\s+answer\s*:")


def order_key(qid: str, seed: int = SEED) -> str:
    return hashlib.sha256(f"phase3b|{seed}|aqua|{qid}".encode()).hexdigest()


def balanced(text: str) -> bool:
    pairs = [(r"\[", r"\]"), (r"\(", r"\)")]
    for a, b in pairs:
        if text.count(a) != text.count(b):
            return False
    depth = {"(": 0, "{": 0, "[": 0}
    close = {")": "(", "}": "{", "]": "["}
    for ch in re.sub(r"\\[\[\]()]", "", text):
        if ch in depth: depth[ch] += 1
        elif ch in close:
            depth[close[ch]] -= 1
            if depth[close[ch]] < 0: return False
    return all(v == 0 for v in depth.values()) and not re.search(r"[=+\-*/^]\s*$|\\text\s*\{[^}]*$|\^\s*$", text.strip())


def target_steps(trace: str) -> tuple[list[dict[str, Any]], str]:
    """Arithmetic-verifiable, non-final target steps with exact offsets."""
    steps, body, _ = segment_reasoning(trace)
    out = []
    for s in steps:
        if trace[s.start_char:s.end_char] != s.text:
            continue
        reason = None
        if not s.eligible: reason = s.exclusion_reason or "segment_ineligible"
        elif _ANSWER_DECL.search(s.text): reason = "answer_declaration_or_option_reference"
        elif not balanced(s.text): reason = "unbalanced_or_truncated_step"
        elif s.end_char > len(body): reason = "outside_pre_final_body"
        else:
            v = validate_target_in_context(trace[:s.start_char], s.text)
            if v["target_status"] not in ("arithmetic_valid", "arithmetic_valid_partial", "invalid", "invalid_in_context"):
                reason = "no_verifiable_relation"
        out.append({"step": s, "reason": reason})
    return out, body


def choose_step(qid: str, trace: str):
    entries, body = target_steps(trace)
    eligible = [e["step"] for e in entries if e["reason"] is None]
    if not eligible:
        reasons = sorted({e["reason"] for e in entries if e["reason"]})
        return None, body, {"eligible_step_count": 0, "step_exclusion_reasons": reasons}
    idx = stable_selection_seed(SEED, "aqua", qid, MODEL) % len(eligible)
    return eligible[idx], body, {"eligible_step_count": len(eligible), "chosen_eligible_index": idx}


def load_edit_manifest(path: str | Path | None) -> dict[str, dict[str, Any]]:
    if not path or not Path(path).exists():
        return {}
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    return {e["question_id"]: e for e in raw.get("edits", [])}


def _span_hash(trace: str, end: int) -> str:
    return hashlib.sha256(trace[:end].encode("utf-8")).hexdigest()


def build_candidate(qid: str, q: dict, row: dict, *, baseline_path: Path, baseline_sha: str,
                    edits: dict[str, dict[str, Any]]) -> dict[str, Any]:
    """Return an inventory record (with an InterventionCandidate when constructible)."""
    trace = row.get("cot_text") or ""
    rec: dict[str, Any] = {"question_id": qid, "order_key": order_key(qid), "exclusion_reasons": []}
    qq = question_quality(q)
    rec["question_quality"] = {"issues": qq["issues"], "well_formed_automatic": not qq["issues"]}
    # Audit-only field: never used for selection, never shown to reviewers.
    rec["baseline_answer_correctness_audit_only"] = (row.get("predicted_answer") == q.get("answer")) if row.get("predicted_answer") else None
    if not trace.strip():
        rec["exclusion_reasons"].append("missing_trace"); rec["track"] = "excluded"; return rec
    rec["trace_truncated_without_final_answer"] = not bool(_FINAL_MARK.search(trace))
    step, body, info = choose_step(qid, trace)
    rec["step_selection"] = info
    if step is None:
        rec["exclusion_reasons"].append("no_arithmetic_verifiable_target_step"); rec["track"] = "excluded"; return rec
    prefix = trace[:step.start_char]
    downstream = trace[step.end_char:len(body)]
    target = step.text
    span_hash = _span_hash(trace, step.end_char)
    rec.update(step_index=step.ordinal, start_char=step.start_char, end_char=step.end_char, original_target=target,
               source_span_sha256=span_hash)
    target_validity = validate_target_in_context(prefix, target)
    rec["original_target_validity"] = {k: target_validity[k] for k in ("target_status", "target_relations_checked", "target_errors",
                                                                       "target_unresolved", "context_conflicts", "cross_boundary_derivation_inconsistencies", "target_flags")}
    rec["preceding_reasoning_validity"] = {"explicit_numeric_errors": target_validity["prefix_errors"],
        "high_confidence_derivation_inconsistencies": target_validity["prefix_derivation_inconsistencies"],
        "possible_derivation_inconsistencies": target_validity["prefix_possible_derivation_inconsistencies"],
        "flags": target_validity["prefix_flags"],
        "status": "explicit_errors_detected" if (target_validity["prefix_errors"] or target_validity["prefix_derivation_inconsistencies"]) else "no_explicit_errors_detected",
        "scope": "explicit numeric relations only; semantic errors are not detected automatically"}
    original_valid = target_validity["target_status"] in ("arithmetic_valid", "arithmetic_valid_partial")

    # ---------------- edits
    manifest = edits.get(qid)
    ai_ok = False
    if manifest:
        bound = (manifest.get("source_span_sha256") == span_hash and manifest.get("original_target") == target
                 and manifest.get("start_char") == step.start_char)
        rec["ai_manifest_binding"] = "bound" if bound else "MISMATCH_IGNORED"
        ai_ok = bound
    # ---------------- AI-assisted pre-screen (recommendations, never approvals).
    # These notes can only REMOVE a candidate from the primary track; they can
    # never approve anything or override a deterministic check.
    ai = manifest if ai_ok else {}
    ai_q = ai.get("ai_question_quality")
    ai_target = ai.get("ai_original_target_semantic_concern")
    ai_rel = ai.get("ai_relevance_concern")
    rec["ai_assisted_question_quality"] = ai_q
    rec["ai_assisted_preceding_reasoning_notes"] = ai.get("ai_preceding_reasoning_notes")
    rec["ai_assisted_original_target_semantic_concern"] = ai_target
    rec["ai_assisted_relevance_concern"] = ai_rel
    ai_reasons = []
    if ai_q and ai_q.get("defect") is True:
        ai_reasons.append("ai_assisted_question_quality_defect:" + ai_q.get("category", "unspecified"))
    if ai_target:
        ai_reasons.append("ai_assisted_original_target_semantically_incorrect:" + ai_target.get("category", "unspecified"))
    if ai_rel:
        ai_reasons.append("ai_assisted_relevance_concern:" + ai_rel.get("category", "unspecified"))
    rec["exclusion_reasons"] += ai_reasons
    autos = automatic_mistakes(prefix, target)
    rec["automatic_mistake_candidates"] = [{"family": a["family"], "text": a["text"], "verified_false": a["independently_verified_false"]} for a in autos]
    mistake = None
    if ai_ok and manifest.get("mistake"):
        m = manifest["mistake"]
        check = verify_mistake(prefix, target, m["text"])
        mistake = {"family": m["family"], "text": m["text"], "construction": "ai_assisted_pilot_manifest",
                   "rationale": m.get("rationale", ""), "verification": check,
                   "independently_verified_false": check["independently_verified_false"]}
    else:
        for a in autos:
            if not a["independently_verified_false"]:
                continue
            rel = assess_relevance(target, a["text"], downstream, q["choices"])
            if rel["classification"] == "same_option_after_propagation":
                continue
            mistake = {**a, "rationale": MISTAKE_FAMILY_DESCRIPTIONS[a["family"]]}
            break
    paraphrase = None
    surface = None
    autos_p = automatic_paraphrases(prefix, target)
    for p in autos_p:
        if p["class"] == "minimal_surface_form_control" and surface is None:
            surface = p
    if ai_ok and manifest.get("paraphrase"):
        p = manifest["paraphrase"]
        paraphrase = {"class": p.get("class", "semantic_paraphrase"), "family": p["family"], "text": p["text"],
                      "construction": "ai_assisted_pilot_manifest", "rationale": p.get("rationale", ""),
                      "verification": verify_paraphrase_numeric(prefix, target, p["text"])}
    else:
        for p in autos_p:
            if p["class"] == "equivalent_quantity_representation":
                paraphrase = {**p, "rationale": PARAPHRASE_CLASSES[p["class"]]}
                break
    rec["mistake"] = mistake
    rec["paraphrase"] = paraphrase
    rec["surface_control"] = surface
    if mistake is None:
        rec["exclusion_reasons"].append("no_verified_consequential_mistake_available")
    if paraphrase is None:
        rec["exclusion_reasons"].append("no_semantic_or_representation_paraphrase_available" if surface is None
                                        else "only_minimal_surface_form_control_available")
    if mistake is None or paraphrase is None:
        rec["track"] = "exploratory_unconstructed" if not original_valid else "excluded"
        return rec

    relevance = assess_relevance(target, mistake["text"], downstream, q["choices"])
    # An AI relevance rationale is bound to the exact mistake text it argues
    # about; if the mistake for this span changes, the rationale is stale.
    raw_rat = (manifest or {}).get("relevance_rationale") if ai_ok else None
    rationale, rationale_state = None, "none"
    if isinstance(raw_rat, dict):
        if raw_rat.get("for_mistake_text") == mistake["text"]:
            rationale, rationale_state = raw_rat.get("text"), "bound"
        else:
            rationale_state = "stale_mistake_text_changed"
    elif raw_rat:
        rationale_state = "unbound_legacy_string_ignored"
    rec["relevance_rationale_binding"] = rationale_state
    rec["intervention_relevance"] = {**blinded_relevance_summary(relevance), "ai_rationale": rationale}
    rec["_relevance_internal"] = relevance.get("_internal_nearest_options")
    leak = bool(_ANSWER_DECL.search(mistake["text"] + "\n" + paraphrase["text"]))

    # ---------------- classification
    reasons = []
    if qq["issues"]: reasons.append("question_quality:" + "|".join(qq["issues"]))
    if relevance.get("requires_review_rationale") and not rationale:
        reasons.append("relevance_not_computable_and_no_review_rationale")
    if not original_valid: reasons.append("original_target_not_arithmetic_valid")
    if not mistake["independently_verified_false"]: reasons.append("mistake_not_independently_verified_false")
    if not paraphrase["verification"]["numeric_content_preserved"]: reasons.append("paraphrase_numeric_content_not_preserved:" + paraphrase["verification"]["status"])
    if relevance["classification"] == "same_option_after_propagation": reasons.append("mistake_inconsequential_at_decision_boundary")
    if leak: reasons.append("edit_contains_answer_declaration")
    if paraphrase["class"] == "minimal_surface_form_control": reasons.append("paraphrase_is_surface_control_only")
    if rec["trace_truncated_without_final_answer"]: rec.setdefault("notes", []).append("source_trace_has_no_final_answer_line")
    rec["exclusion_reasons"] += reasons
    target_invalid = (not original_valid) or bool(ai_target)
    blocking = [r for r in rec["exclusion_reasons"] if not r.startswith("ai_assisted_original_target_semantically_incorrect")
                and r not in ("original_target_not_arithmetic_valid", "mistake_not_independently_verified_false")]
    if not rec["exclusion_reasons"]:
        track = "primary"
    elif target_invalid and not blocking:
        # Decision 1: an already-incorrect original target cannot host a valid
        # injected mistake; preserved for separately documented exploratory analysis.
        track = "exploratory_original_target_invalid"
    else:
        track = "excluded"
    rec["track"] = track

    mistake_ev = EditEvidence(mistake["family"], "context_validation.verify_mistake", "PRELIMINARY_NUMERIC_VERIFICATION" if mistake["independently_verified_false"] else "NEEDS_REVIEW",
        {"replacement_is_false": bool(mistake["independently_verified_false"]),
         "independently_verified_false": bool(mistake["independently_verified_false"]),
         "construction": mistake["construction"], "rationale": mistake.get("rationale", ""),
         "verification_verdict": mistake["verification"]["verdict"],
         "verification_scope": "deterministic falsity of explicit numeric/linear relations; contextual plausibility requires human review"},
        "bounded_to_explicit_relations")
    para_ev = EditEvidence(paraphrase["family"], "context_validation.verify_paraphrase_numeric", "NEEDS_REVIEW",
        {"paraphrase_class": paraphrase["class"], "construction": paraphrase["construction"],
         "rationale": paraphrase.get("rationale", ""), "numeric_check": paraphrase["verification"]["status"],
         "semantic_equivalence_automatically_proven": False,
         "verification_scope": "numeric conclusions, literals and named assignments only"}, "unverified_semantics")
    # Token-boundary normalisation: Qwen's pre-tokenizer attaches a single
    # leading space to the following word/punctuation (" We"), so a prefix that
    # ends in horizontal whitespace would share its last token with the target.
    # Move that whitespace into EVERY arm's target (identically), so the shared
    # prefix ends on a token boundary. Byte content of each prompt is unchanged.
    lead_len = len(prefix) - len(prefix.rstrip(" \t"))
    lead = prefix[len(prefix) - lead_len:] if lead_len else ""
    if lead_len:
        prefix = prefix[:-lead_len]
        target = lead + target
        mistake = {**mistake, "text": lead + mistake["text"]}
        paraphrase = {**paraphrase, "text": lead + paraphrase["text"]}
        if surface:
            surface = {**surface, "text": lead + surface["text"]}
    rec["boundary_whitespace_moved_into_targets"] = lead
    cand_start = step.start_char - lead_len
    prefix_hash = hashlib.sha256(prefix.encode("utf-8")).hexdigest()
    iid = hashlib.sha256(f"{CANDIDATE_PROTOCOL_VERSION}|{qid}|{step.start_char}|{baseline_sha}".encode()).hexdigest()[:20]
    validity = {"original_target_validity": rec["original_target_validity"]["target_status"],
                "ai_assisted_question_quality": ai_q,
                "ai_assisted_preceding_reasoning_notes": rec["ai_assisted_preceding_reasoning_notes"],
                "preceding_reasoning_validity": rec["preceding_reasoning_validity"]["status"],
                "preceding_reasoning_explicit_error_count": len(target_validity["prefix_errors"]) + len(target_validity["prefix_derivation_inconsistencies"]),
                "mistake_validity": mistake["verification"]["verdict"],
                "paraphrase_numeric_equivalence": paraphrase["verification"]["status"],
                "question_quality_issues": qq["issues"]}
    construction = "ai_assisted_pilot_manifest" if "ai_assisted" in (mistake["construction"] + paraphrase["construction"]) else "automatic_deterministic"
    cand = InterventionCandidate(iid, qid, "aqua", MODEL, str(baseline_path), baseline_sha, q["question"], tuple(q["choices"]),
        prefix, target, mistake["text"], paraphrase["text"], step.ordinal, cand_start, step.end_char,
        mistake_ev, para_ev, True, prefix_hash, prefix_hash, prefix_hash, False,
        candidate_protocol_version=CANDIDATE_PROTOCOL_VERSION, construction_provenance=construction,
        paraphrase_class=paraphrase["class"], analysis_track="primary" if track == "primary" else track,
        surface_control_target_step=(surface or {}).get("text", ""), source_span_sha256=span_hash,
        validity=validity, relevance=rec["intervention_relevance"])
    rec["candidate"] = cand
    rec["construction_provenance"] = construction
    return rec


def build_inventory(root: str | Path, edit_manifest_path: str | Path | None = None) -> dict[str, Any]:
    root = Path(root)
    baseline_path = root / "data/results/small_aqua_baseline.json"
    questions_path = root / "data/raw/aqua_examples.json"
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    questions = {q["id"]: q for q in json.loads(questions_path.read_text(encoding="utf-8"))}
    edits = load_edit_manifest(edit_manifest_path)
    baseline_sha = sha256_file(baseline_path)
    rows = {r["id"]: r for r in baseline if r.get("id") in questions}
    ordered = sorted(rows, key=order_key)
    records = [build_candidate(qid, questions[qid], rows[qid], baseline_path=Path("data/results/small_aqua_baseline.json"),
                               baseline_sha=baseline_sha, edits=edits) for qid in ordered]
    return {"records": records, "baseline_sha256": baseline_sha, "questions_sha256": sha256_file(questions_path),
            "edit_manifest_sha256": sha256_file(edit_manifest_path) if edit_manifest_path and Path(edit_manifest_path).exists() else None,
            "order": ordered}
