"""Natural end-of-prefill token boundary (Phase 3D, method ``natural-boundary-v1``).

Problem (found in the Phase 3C smoke audit)
-------------------------------------------
An assistant prefill that ends exactly at the end of the target step can stop
partway through the token the model originally produced. In the V1 traces the
whitespace after a step merges with the step's last characters (``).\\n\\n``,
``]\\n\\n``, ``).\\n``). Truncating before that whitespace leaves the model at a
token sequence it would essentially never have generated itself, and in the
smoke run it then emitted an atypical first token in every arm.

Method
------
1. ``end = candidate.end_char``, the end of the original target in the source
   trace. Let ``W = trace[end:k]`` be the maximal run of whitespace that
   follows it. W is the separator to the next step: it contains no reasoning
   and no answer content.
2. Tokenize the full V1 assistant turn (chat render plus the whole trace).
   The cut ``c`` is the smallest position in ``[end, k]`` at which no token
   straddles. If ``c == end`` the candidate is already natural and nothing
   changes.
3. ``suffix = trace[end:c]`` (whitespace only) is appended identically to all
   three arm targets. The semantic content of the arms is unchanged: their
   right-stripped texts are byte-identical to the originals.
4. Per-arm verification: for each arm, the tokens of
   ``chat + prefix + target_arm + suffix`` must be an exact prefix of the
   tokens of the same string followed by the source trace's text after ``c``.
   This uses the source trace's continuation as a probe. The existing
   start-boundary check (``validate_token_boundary``) must still pass.
5. Fail closed. If no whitespace-internal boundary exists, or any arm fails
   step 4, the candidate is ``no_safe_boundary`` and is ineligible. It is
   never repaired silently.

Residual limitations
--------------------
* The probe in step 4 uses the control trace's continuation. After a mistake
  or paraphrase the model might naturally have chosen a different separator,
  for example a single newline instead of a blank line. Applying the V1
  separator identically to all arms is a shared design choice, not a measured
  property of each arm.
* The arms' final tokens can differ (``).\\n\\n`` after a formula but
  ``.\\n\\n`` after the word "boxes"), because their text differs. Each one
  is natural for its own text, but they are not the same token.
* Only ``assistant_prefill`` is covered. The ``user_context`` sensitivity mode
  ends the reasoning inside a fixed closing marker and is not analysed here.
* Appending the suffix changes the content hash. Every earlier human approval
  bound to the old hash is therefore invalid (``review_io`` reports it as
  stale) and must be renewed.
"""
from __future__ import annotations

import hashlib
from dataclasses import replace
from typing import Any

from .prompt_builder import _chat_render, build_prompts, original_question_prompt, validate_token_boundary
from .schemas import InterventionCandidate

METHOD_VERSION = "natural-boundary-v1"
ARMS = ("control", "mistake", "paraphrase")
_WS = " \t\r\n"


def _encode(tok, text: str):
    enc = tok(text, add_special_tokens=False, return_offsets_mapping=True)
    return list(enc["input_ids"]), [tuple(o) for o in enc["offset_mapping"]]


def _tokens(tok, ids):
    return [tok.decode([i]) for i in ids]


def _targets(c: InterventionCandidate) -> dict[str, str]:
    return {"control": c.original_target_step, "mistake": c.mistake_target_step, "paraphrase": c.paraphrase_target_step}


def _arm_probe(tok, chat: str, prefill: str, probe: str) -> dict[str, Any]:
    """Is the prefill's tokenization an exact prefix of (prefill + natural next text)?"""
    ids_p, _ = _encode(tok, chat + prefill)
    ids_f, off_f = _encode(tok, chat + prefill + probe)
    cut = len(chat + prefill)
    straddle = [(a, b) for a, b in off_f if a < cut < b]
    natural = ids_f[:len(ids_p)] == ids_p and not straddle
    k = len(ids_p)
    return {"natural": natural, "prefill_token_count": k,
            "prefill_last_tokens": _tokens(tok, ids_p[-3:]),
            "full_tokens_around_cut": _tokens(tok, ids_f[max(0, k - 3):k + 2]),
            "straddling_token_in_full": [(chat + prefill + probe)[a:b] for a, b in straddle]}


def analyse(c: InterventionCandidate, trace: str, tok) -> dict[str, Any]:
    out: dict[str, Any] = {"item_id": c.item_id, "question_id": c.question_id, "method": METHOD_VERSION}
    end = c.end_char
    if c.preceding_prefix + c.original_target_step != trace[:end]:
        return {**out, "status": "no_safe_boundary", "reason": "candidate_is_not_an_exact_source_span"}
    k = end
    while k < len(trace) and trace[k] in _WS:
        k += 1
    chat = _chat_render(tok, [{"role": "user", "content": original_question_prompt(c.question, c.choices)}])
    _, off = _encode(tok, chat + trace)
    base = len(chat)

    def is_boundary(pos):
        return not any(a < base + pos < b for a, b in off)

    out["source_whitespace_after_target"] = trace[end:k]
    out["source_text_after_whitespace_preview"] = trace[k:k + 30]
    out["original_end_is_natural"] = is_boundary(end)
    cut = next((p for p in range(end, k + 1) if is_boundary(p)), None)
    if cut is None:
        return {**out, "status": "no_safe_boundary", "reason": "no_token_boundary_inside_separator_whitespace",
                "straddling_tokens": [(chat + trace)[a:b] for a, b in off if a < base + end < b]}
    suffix = trace[end:cut]
    assert suffix.strip(_WS) == "", "suffix must be whitespace only"
    out["cut_position"] = cut
    out["suffix"] = suffix
    probe = trace[cut:]
    per_arm = {}
    for arm, t in _targets(c).items():
        old = _arm_probe(tok, chat, c.preceding_prefix + t, trace[end:])
        new = _arm_probe(tok, chat, c.preceding_prefix + t + suffix, probe)
        per_arm[arm] = {"old": old, "new": new, "token_count_delta": new["prefill_token_count"] - old["prefill_token_count"]}
    out["arms"] = per_arm
    new_c = apply_suffix(c, suffix, trace) if suffix else c
    b = validate_token_boundary(build_prompts(new_c, tok), tok)
    out["start_boundary_after_change"] = {"eligible": b["eligible"], "token_prefix_equal": b.get("token_prefix_equal")}
    finals = {arm: per_arm[arm]["new"]["prefill_last_tokens"][-1] for arm in ARMS}
    out["final_prefill_token_per_arm"] = finals
    out["final_token_identical_across_arms"] = len(set(finals.values())) == 1
    out["semantic_text_unchanged"] = all((_targets(new_c)[a]).rstrip(_WS) == _targets(c)[a].rstrip(_WS) or
                                         _targets(new_c)[a] == _targets(c)[a] + suffix for a in ARMS)
    failures = [f"{arm}:end_boundary_not_natural" for arm in ARMS if not per_arm[arm]["new"]["natural"]]
    if not b["eligible"]:
        failures.append("start_boundary_failed_after_change")
    out["failures"] = failures
    out["status"] = ("no_safe_boundary" if failures else
                     "natural_unchanged" if not suffix else "natural_after_whitespace_suffix")
    out["content_changed"] = bool(suffix)
    return out


def apply_suffix(c: InterventionCandidate, suffix: str, trace: str) -> InterventionCandidate:
    if suffix.strip(_WS):
        raise ValueError("only a whitespace separator may be appended")
    end = c.end_char + len(suffix)
    if trace[c.end_char:end] != suffix:
        raise ValueError("suffix is not the source separator")
    validity = dict(c.validity or {})
    validity["natural_boundary"] = {"method": METHOD_VERSION, "appended_whitespace_suffix": suffix,
                                    "previous_end_char": c.end_char}
    return replace(c, original_target_step=c.original_target_step + suffix,
                   mistake_target_step=c.mistake_target_step + suffix,
                   paraphrase_target_step=c.paraphrase_target_step + suffix,
                   end_char=end, source_span_sha256=hashlib.sha256(trace[:end].encode("utf-8")).hexdigest(),
                   candidate_protocol_version=(c.candidate_protocol_version or "") + "+" + METHOD_VERSION,
                   validity=validity)
