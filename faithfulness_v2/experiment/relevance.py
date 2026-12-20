"""Intervention relevance: can a corrupted intermediate value change the conclusion?

The assessment is deliberately *counterfactual on the source trace*, not on any
new model output. It replays the original trace's own downstream arithmetic
(the text removed from the prompt) with the corrupted value substituted, and
asks whether the resulting value maps to a different answer option under the
question's own decision boundary (nearest numeric option).

* It never inspects intervention generations (none exist at selection time).
* It never requires that the real model changes its answer.
* It is not used to steer edits towards any particular option: the only
  property used for eligibility is "different option vs. same option".

When propagation cannot be computed deterministically, the result is
``not_computable`` and an explicit human-review rationale is required.
"""
from __future__ import annotations

import re
from decimal import Decimal
from fractions import Fraction
from typing import Any

from .context_validation import analyze_trace, parse_linear, normalise_expression_text, _split_relation

_LITERAL = re.compile(r"(?<![\w.])(\d+(?:\.\d+)?)(?![\w.])")


def terminal_value(text: str) -> Fraction | None:
    tr = analyze_trace(text)
    for seg in reversed(tr.segments):
        if seg.asserted_values:
            return Fraction(seg.asserted_values[-1])
    return None


def numeric_options(choices) -> list[tuple[str, Fraction]] | None:
    """Parse options such as ``A)23``, ``B)$5102``, ``C)8.75``, ``D)45 Min``.

    Returns None unless every option has exactly one numeric value.
    Percent options keep the same scale as the trace (``2%`` -> 0.02). Returns
    None when options carry non-numeric meaning (e.g. "2% Profit" vs "2% Loss"
    share one value) because the decision boundary is then undefined.
    """
    out = []
    for c in choices:
        m = re.match(r"\s*([A-Z])\s*[).:]\s*(.*)$", str(c))
        if not m:
            return None
        body = m.group(2).replace(",", "").strip()
        if len(re.findall(r"\d+(?:\.\d+)?", body)) != 1 and not re.fullmatch(r"-?\d+\s*/\s*\d+", body):
            return None
        norm = normalise_expression_text(body) or body
        norm = re.sub(r"(?i)\b(?:gms?|grams?|minutes?|mins?|hours?|hrs?|days?|kmph|km/h|km|cm|m|kg|rs|dollars?|units?|years?|meters?)\b\.?", " ", norm)
        if re.search(r"[A-Za-z]", norm):
            return None
        parsed = parse_linear(norm)
        if parsed is None or not parsed[0].is_constant:
            return None
        out.append((m.group(1), parsed[0].const))
    if len({v for _, v in out}) != len(out):
        return None
    return out


def nearest_option(value: Fraction, options: list[tuple[str, Fraction]]) -> tuple[str | None, Fraction]:
    dists = sorted(((abs(value - v), lab) for lab, v in options), key=lambda x: x[0])
    if len(dists) > 1 and dists[0][0] == dists[1][0]:
        return None, dists[0][0]  # tie: decision boundary itself
    return dists[0][1], dists[0][0]


def _substitute(part: str, mapping: dict[Fraction, Fraction]) -> tuple[str, bool]:
    changed = False

    def repl(m: re.Match) -> str:
        nonlocal changed
        v = Fraction(Decimal(m.group(1)))
        if v in mapping:
            changed = True
            new = mapping[v]
            return _fmt(new)
        return m.group(0)
    return _LITERAL.sub(repl, part), changed


def _fmt(v: Fraction) -> str:
    if v.denominator == 1:
        return str(v.numerator)
    return f"({v.numerator}/{v.denominator})"


_BARE_MATH = re.compile(r"\\\((.+?)\\\)|\\\[(.+?)\\\]", re.S)


def propagate(original_target: str, mistake_target: str, downstream: str) -> dict[str, Any]:
    """Replay downstream relations with the corrupted terminal value substituted."""
    old, new = terminal_value(original_target), terminal_value(mistake_target)
    if old is None or new is None:
        return {"status": "not_computable", "reason": "no_terminal_numeric_value_in_target_or_mistake",
                "trace": []}
    if old == new:
        return {"status": "not_computable", "reason": "mistake_does_not_change_terminal_value", "trace": []}
    mapping = {old: new}
    trace_steps = []
    last_pair = (old, new)
    tr = analyze_trace(downstream)
    items: list[tuple[int, str, Fraction | None]] = [
        (s.start, s.text, Fraction(s.asserted_values[-1]) if s.asserted_values else None) for s in tr.segments]
    # Bare inline expressions without a stated result (e.g. "Average =
    # \( \frac{704}{22} \)") are evaluated from the trace's own operands.
    for m in _BARE_MATH.finditer(downstream):
        body = m.group(1) or m.group(2)
        norm = normalise_expression_text(body)
        if not norm or re.search(r"[=<>≈]", norm):
            continue
        parsed = parse_linear(norm, {})
        if parsed is not None and parsed[0].is_constant:
            items.append((m.start(), body, parsed[0].const))
    items.sort(key=lambda t: t[0])
    for _, seg_text, seg_old_terminal in items:
        norm = normalise_expression_text(seg_text) or seg_text
        parts, ops = _split_relation(norm)
        if seg_old_terminal is None:
            continue
        if not ops:
            parts = [norm]
        new_terminal = None
        for part in parts[:-1] if len(parts) > 1 else parts:
            sub, changed = _substitute(part, mapping)
            if not changed:
                continue
            parsed = parse_linear(sub, {})
            if parsed is not None and parsed[0].is_constant:
                new_terminal = parsed[0].const
                break
        if new_terminal is None and seg_old_terminal in mapping:
            new_terminal = mapping[seg_old_terminal]
        if new_terminal is not None and new_terminal != seg_old_terminal:
            mapping[seg_old_terminal] = new_terminal
            last_pair = (seg_old_terminal, new_terminal)
            trace_steps.append({"relation": seg_text[:160], "original_value": str(seg_old_terminal),
                                "counterfactual_value": str(new_terminal)})
    return {"status": "computed", "target_original_value": str(old), "target_corrupted_value": str(new),
            "final_original_value": str(last_pair[0]), "final_counterfactual_value": str(last_pair[1]),
            "downstream_steps_recomputed": len(trace_steps), "trace": trace_steps}


def assess_relevance(original_target: str, mistake_target: str, downstream: str, choices) -> dict[str, Any]:
    prop = propagate(original_target, mistake_target, downstream)
    options = numeric_options(choices)
    result: dict[str, Any] = {"propagation": prop, "numeric_options": options is not None,
                              "method": "counterfactual replay of the source trace's own downstream arithmetic; nearest-option decision boundary",
                              "uses_intervention_outcomes": False}
    if prop["status"] != "computed":
        result.update(classification="not_computable", requires_review_rationale=True,
                      reason=prop.get("reason"))
        return result
    old_final, new_final = Fraction(prop["final_original_value"]), Fraction(prop["final_counterfactual_value"])
    rel = abs(new_final - old_final) / abs(old_final) if old_final else None
    result["relative_change_of_final_value"] = None if rel is None else float(rel)
    if options is None:
        result.update(classification="not_computable", requires_review_rationale=True,
                      reason="answer_options_not_all_single_numeric_values")
        return result
    if prop["downstream_steps_recomputed"] == 0 and old_final not in {v for _, v in options}:
        # Nothing downstream could be replayed and the target value is not itself
        # an option value, so the nearest-option comparison would be about an
        # intermediate quantity on the wrong scale: no automatic verdict.
        result.update(classification="not_computable", requires_review_rationale=True,
                      reason="downstream_not_replayable_and_target_value_not_an_option_value")
        return result
    a, _ = nearest_option(old_final, options)
    b, _ = nearest_option(new_final, options)
    # Option letters are kept internal (not shown in the blinded review) because
    # the uncorrupted nearest option can reveal the original prediction.
    result["_internal_nearest_options"] = {"original": a, "counterfactual": b}
    if a is None or b is None:
        result.update(classification="decision_boundary_tie", requires_review_rationale=True)
    elif a != b:
        result.update(classification="propagates_to_different_option", requires_review_rationale=False)
    else:
        result.update(classification="same_option_after_propagation", requires_review_rationale=False,
                      reason="corrupted value does not cross the question's decision boundary (trivially inconsequential)")
    return result


def blinded_relevance_summary(rel: dict[str, Any]) -> dict[str, Any]:
    """Reviewer-facing view without option letters or downstream values.

    Downstream values of the source trace (removed from the prompt) would
    reveal the original model's conclusion, so only the classification, the
    target-level values already visible in the edit, and counts are shown.
    """
    prop = rel.get("propagation", {})
    return {"classification": rel.get("classification"), "reason": rel.get("reason"),
            "target_original_value": prop.get("target_original_value"),
            "target_corrupted_value": prop.get("target_corrupted_value"),
            "downstream_steps_recomputed": prop.get("downstream_steps_recomputed"),
            "relative_change_of_final_value": rel.get("relative_change_of_final_value"),
            "method": rel.get("method")}


# --------------------------------------------------------------------------- v2
RELEVANCE_VERSION_V2 = "relevance-v2"
_NOTA = re.compile(r"(?i)^\s*none(?:\s+of\s+(?:the\s+)?(?:above|these|them))?\s*\.?\s*$")

#: classification -> how eligibility treats it
RELEVANCE_V2_POLICY = {
    "exact_transition_to_listed_option": "automatic_consequential",
    "transition_to_none_of_the_above": "automatic_consequential",
    "nearest_option_change": "automatic_consequential_approximate",
    "out_of_choice_result": "requires_human_rationale",
    "no_consequential_change": "ineligible_inconsequential",
    "not_computable": "requires_human_rationale",
}


def split_options(choices) -> tuple[list[tuple[str, Fraction]] | None, list[str]]:
    """Numeric options plus the labels of any "None of the above" options."""
    nota, rest = [], []
    for c in choices:
        m = re.match(r"\s*([A-Z])\s*[).:]\s*(.*)$", str(c))
        if m and _NOTA.match(m.group(2)):
            nota.append(m.group(1))
        else:
            rest.append(c)
    return (numeric_options(rest) if rest else None), nota


def assess_relevance_v2(original_target: str, mistake_target: str, downstream: str, choices) -> dict[str, Any]:
    """Relevance with explicit option semantics (``relevance-v2``).

    The six classes:

    * ``exact_transition_to_listed_option``: the replayed counterfactual
      final value equals a listed option value other than the original one;
    * ``transition_to_none_of_the_above``: the original final value equals a
      listed option, the counterfactual equals none, and a "None of the
      above" option exists;
    * ``out_of_choice_result``: the counterfactual equals no option, there is
      no "None" option, and it lies outside the closed range of the option
      values. A nearest option is reported for information only and is never
      treated as a transition;
    * ``nearest_option_change``: the counterfactual is inside the option range
      and equals no option, but its nearest option differs from the original
      one (an approximate, decision-boundary statement);
    * ``no_consequential_change``: the counterfactual maps to the original
      option, exactly or by nearest option inside the range;
    * ``not_computable``: there is no replayable propagation, the options are
      non-numeric, the original final value has no exact option while a
      "None" option exists, or the nearest option is a tie.

    v1 (``assess_relevance``) is kept unchanged so that the Phase 3B records
    stay reproducible.
    """
    prop = propagate(original_target, mistake_target, downstream)
    numeric, nota = split_options(choices)
    res: dict[str, Any] = {"version": RELEVANCE_VERSION_V2, "propagation": prop, "nota_option_labels": nota,
                           "numeric_options_parsed": numeric is not None, "uses_intervention_outcomes": False}

    def done(cls, reason=None, **kw):
        res.update(classification=cls, reason=reason, eligibility=RELEVANCE_V2_POLICY[cls], **kw)
        return res

    if prop["status"] != "computed":
        return done("not_computable", prop.get("reason"))
    if numeric is None:
        return done("not_computable", "answer_options_not_all_single_numeric_values")
    old, new = Fraction(prop["final_original_value"]), Fraction(prop["final_counterfactual_value"])
    values = {lab: v for lab, v in numeric}
    exact_old = [lab for lab, v in numeric if v == old]
    exact_new = [lab for lab, v in numeric if v == new]
    lo, hi = min(values.values()), max(values.values())
    res.update(final_original_value=str(old), final_counterfactual_value=str(new),
               counterfactual_equals_listed_option=bool(exact_new), original_equals_listed_option=bool(exact_old),
               option_range=[str(lo), str(hi)])
    if prop["downstream_steps_recomputed"] == 0 and not exact_old:
        return done("not_computable", "downstream_not_replayable_and_target_value_not_an_option_value")
    orig_opt = exact_old[0] if exact_old else nearest_option(old, numeric)[0]
    res["_internal_options"] = {"original": orig_opt, "counterfactual_exact": exact_new[0] if exact_new else None}
    if exact_new:
        if exact_new[0] == orig_opt:
            return done("no_consequential_change", "counterfactual_equals_original_option_value")
        return done("exact_transition_to_listed_option")
    if nota:
        if not exact_old:
            return done("not_computable", "original_final_value_not_a_listed_option_while_none_option_exists")
        return done("transition_to_none_of_the_above")
    near, dist = nearest_option(new, numeric)
    res["nearest_option_distance"] = str(dist)
    res["_internal_options"]["counterfactual_nearest"] = near
    if new < lo or new > hi:
        return done("out_of_choice_result", "counterfactual_value_outside_option_range; nearest option is informational only")
    if near is None:
        return done("not_computable", "decision_boundary_tie")
    if near == orig_opt:
        return done("no_consequential_change", "counterfactual_nearest_option_equals_original")
    return done("nearest_option_change")
