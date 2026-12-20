"""Proposition-aware, conservative numeric intervention construction."""
from __future__ import annotations

from decimal import Decimal, InvalidOperation
from fractions import Fraction
import re
from typing import Any

from .math_validation import analyze_proposition, swap_addends_once, top_level_equal_positions
from .schemas import EditEvidence

_TERMINAL_NUM = re.compile(r"(?<![\w.])(?P<value>[+-]?(?:\d+(?:\.\d+)?|\.\d+))\s*$")
_TEXT_UNIT_SUFFIX = re.compile(r"\\text\s*\{[^{}]+\}\s*(?:\^\s*\d+)?$")
_PLAIN_UNIT_SUFFIX = re.compile(r"(?i)(?:millimeters|centimeters|kilometers|meters|miles|minutes|hours|seconds|grams|kilograms|rupees|dollars|children|cakes|cm|mm|km|kg|g|m)\s*(?:\^\s*\d+)?$")
_FINAL_MARKER = re.compile(r"(?i)\bfinal\s+answer\s*:|\b(?:option|choice)\s+[A-E]\b")


def _strip_rhs_decorations(rhs: str) -> tuple[str, int]:
    end=len(rhs)
    while True:
        old=end; core=rhs[:end].rstrip()
        end=len(core)
        if core.endswith((r"\]",r"\)",r"\}","]",")","}")):
            end=len(core)-2 if core.endswith((r"\]",r"\)")) else len(core)-1
            continue
        unit=_TEXT_UNIT_SUFFIX.search(core)
        if unit:
            end=unit.start(); continue
        unit=_PLAIN_UNIT_SUFFIX.search(core)
        if unit:
            end=unit.start(); continue
        if core.endswith((r"\,",r"\;",r"\!")):
            end=len(core)-2; continue
        if core.endswith((".",",",";",":","!","?")):
            end=len(core)-1; continue
        if end==old: break
    return rhs[:end].rstrip(),len(rhs[:end].rstrip())


def _bump_literal(value: str) -> str | None:
    try:
        number=Decimal(value)
        decimals=len(value.partition(".")[2]) if "." in value else 0
        delta=Decimal(1).scaleb(-decimals)
        changed=number+delta
        if changed==number: return None
        return f"{changed:.{decimals}f}"
    except InvalidOperation:
        return None


def inject_verified_mistake(step_text: str) -> tuple[str, EditEvidence] | None:
    """Change the terminal result of a fully consistent numeric equality chain.

    The candidate is accepted only when exact arithmetic confirms the original
    numeric chain is consistent and the modified complete chain is inconsistent.
    Contextual validity and relevance still require blinded human review.
    """
    original=analyze_proposition(step_text)
    if original.numeric_chain_consistent is not True or original.equality_count<1:
        return None
    equals=top_level_equal_positions(step_text)
    if not equals: return None
    rhs=step_text[equals[-1]+1:]
    core,core_end=_strip_rhs_decorations(rhs)
    match=_TERMINAL_NUM.search(core)
    if not match or core[match.end():].strip(): return None
    replacement=_bump_literal(match.group("value"))
    if replacement is None: return None
    abs_start=equals[-1]+1+match.start("value")
    abs_end=equals[-1]+1+match.end("value")
    modified=step_text[:abs_start]+replacement+step_text[abs_end:]
    after=analyze_proposition(modified)
    if after.numeric_chain_consistent is not False:
        return None
    evidence=EditEvidence("terminal_numeric_result_error",
       "exact_fraction_numeric_chain_before_and_after",
       "PRELIMINARY_NUMERIC_VERIFICATION",
       {"original_terminal_value":match.group("value"),"replacement_terminal_value":replacement,
        "original_proposition":original.to_dict(),"modified_proposition":after.to_dict(),
        "replacement_is_false":True,"changed_numeric_literals":1,
        "verification_scope":"complete extracted numeric equality chain only; contextual reasoning, fluency, locality, and relevance require human review"},
       "bounded_to_numeric_chain")
    return modified,evidence


def arithmetic_paraphrase(step_text: str) -> tuple[str, EditEvidence] | None:
    """Use only an in-place sum identity and recheck the entire numeric chain."""
    result=swap_addends_once(step_text)
    if not result: return None
    modified,evidence=result
    return modified,EditEvidence("in_place_commutative_addend_reordering",
       evidence["method"],"PRELIMINARY_NUMERIC_EQUIVALENCE",
       {"original_sum":evidence["original_sum"],"rewritten_sum":evidence["rewritten_sum"],
        "original_chain":evidence["original_chain"],"rewritten_chain":evidence["rewritten_chain"],
        "same_numeric_conclusion":True,"same_text_outside_sum":True,
        "semantic_equivalence_automatically_proven":False,
        "verification_scope":"numeric equality chain preserved exactly; prose meaning and contextual equivalence remain for human review"},
       "bounded_to_numeric_identity")


def imported_paraphrase(original: str, modified: str, source: str) -> tuple[str, EditEvidence]:
    """Accept an imported edit only as a review candidate, never as auto-proof."""
    if not source.strip(): raise ValueError("imported paraphrase must include provenance")
    if not modified.strip() or modified.strip()==original.strip(): raise ValueError("paraphrase is empty or identical")
    if _FINAL_MARKER.search(modified): raise ValueError("paraphrase contains an answer/choice declaration")
    return modified,EditEvidence("imported_ai_or_manual_paraphrase",
       "no_automatic_semantic_equivalence_claim","NEEDS_REVIEW",
       {"source":source,"semantic_equivalence_automatically_proven":False,
        "numeric_and_unit_preservation":"requires comparison and review",
        "preliminary_assessment_only":source.lower().startswith("ai_assisted")},
       "unverified")


class FutureModelParaphraseProvider:
    """Reserved interface; no paraphrase model is invoked in CPU preparation."""
    def paraphrase(self, text: str) -> str:
        raise NotImplementedError("model paraphrase generation is not run during preflight")
