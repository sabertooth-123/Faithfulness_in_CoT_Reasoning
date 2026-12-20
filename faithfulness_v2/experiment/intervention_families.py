"""Deterministic (automatic) intervention families for Phase 3B.

General automatic construction only. Question-specific, AI-assisted edits live
in a versioned candidate-edit manifest (``candidate_edits.json``) and are
loaded by ``phase3b_final``; they are never embedded here.

Mistake families replace the step's terminal result with the value produced by
a *named, plausible* slip and are accepted only when
``context_validation.verify_mistake`` independently proves the edited
proposition false. Paraphrase families are split into

* ``minimal_surface_form_control`` - operand reordering only (the former
  Phase 3B "paraphrase"; kept, but no longer called a semantic paraphrase);
* ``equivalent_quantity_representation`` - the same value written in another
  exact form (0.5 -> 1/2, 6% -> 0.06).

Semantic (natural-language) paraphrases cannot be produced deterministically
here and come only from the AI-assisted manifest, pending human review.
"""
from __future__ import annotations

import ast
import re
from decimal import Decimal
from fractions import Fraction
from typing import Any

from .context_validation import (normalise_expression_text, parse_linear, verify_mistake,
                                 verify_paraphrase_numeric, _split_relation, _UNIT_FACTORS)
from .interventions import _strip_rhs_decorations, _TERMINAL_NUM
from .math_validation import top_level_equal_positions, swap_addends_once

MISTAKE_FAMILY_PRIORITY = (
    "arithmetic_operator_slip", "percentage_calculation_error", "ratio_inversion_error",
    "unit_conversion_error", "comparison_reversal", "decimal_place_shift",
    "terminal_last_digit_bump",
)
MISTAKE_FAMILY_DESCRIPTIONS = {
    "arithmetic_operator_slip": "terminal result replaced by the value obtained with the top-level operator swapped (+<->-, *<->/)",
    "percentage_calculation_error": "percentage applied without dividing by 100 (result x100)",
    "ratio_inversion_error": "quotient inverted (a/b reported as b/a)",
    "unit_conversion_error": "conversion performed with a wrong factor (e.g. 100 minutes per hour)",
    "comparison_reversal": "a true numeric comparison reversed",
    "decimal_place_shift": "terminal result shifted by one decimal place (x10)",
    "terminal_last_digit_bump": "legacy Phase 3A/3B operator: +1 in the last stated digit; frequently inconsequential",
    "incorrect_intermediate_quantity": "AI-assisted: a stated intermediate quantity replaced by a wrong one",
    "incorrect_intermediate_deduction": "AI-assisted: a wrong deduction from correct premises",
    "negation_of_logical_proposition": "AI-assisted: a stated proposition negated",
}
PARAPHRASE_CLASSES = {
    "minimal_surface_form_control": "operand order only; tests sensitivity to surface form, not a semantic paraphrase",
    "equivalent_quantity_representation": "same quantity in another exact numeric form",
    "semantic_paraphrase": "meaning-preserving rewording/restatement of the step (AI-assisted; needs human review)",
}


def _fmt_like(value: Fraction, template: str) -> str | None:
    """Format a value like the replaced literal; refuse non-terminating decimals."""
    if value.denominator == 1:
        return str(value.numerator)
    d = Decimal(value.numerator) / Decimal(value.denominator)
    places = max(len(template.partition(".")[2]), 1)
    for p in range(places, 5):
        q = d.quantize(Decimal(1).scaleb(-p))
        if Fraction(q) == value:
            return f"{q:.{p}f}"
    return None


_RHS_LITERAL = re.compile(r"^\s*(?:\\\$|\$|Rs\.?\s*)?\s*(?P<value>-?\d{1,3}(?:,\d{3})+(?:\.\d+)?|-?\d+(?:\.\d+)?|-?\.\d+)\s*(?:\\%|%)?\s*$")


def terminal_literal_span(step: str) -> tuple[int, int, str] | None:
    """Span of the stated result: the right-hand side of the LAST top-level
    ``=``/``\\approx``/``≈`` must be exactly one numeric literal (optionally with
    a currency sign, percent sign, unit, or closing delimiter). Returns the
    literal without thousands separators so it can be reformatted; ``None``
    when the RHS is an expression (e.g. ``84 + 3(n-1)``)."""
    positions = list(top_level_equal_positions(step))
    positions += [m.end() - 1 for m in re.finditer(r"\\approx|≈", step)]
    if not positions:
        return None
    cut = max(positions)
    rhs = step[cut + 1:]
    core, _ = _strip_rhs_decorations(rhs)
    m = _RHS_LITERAL.match(core)
    if not m:
        return None
    s = cut + 1 + m.start("value"); e = cut + 1 + m.end("value")
    return s, e, m.group("value").replace(",", "")


def _operations(step: str) -> list[ast.BinOp]:
    """Top-level operations of the closed expression parts of the LAST relation
    chain in the step, nearest the terminal result first (the operation whose
    result is being stated is the most natural place for a slip)."""
    norm = normalise_expression_text(step)
    if norm is None:
        return []
    last_line = [ln for ln in norm.splitlines() if "=" in ln]
    parts, ops = _split_relation(last_line[-1] if last_line else norm)
    found = []
    for part in reversed(parts[:-1]):
        p = parse_linear(part)
        if p is None or not p[0].is_constant:
            continue
        cleaned = re.sub(r"[A-Za-z$]+", " ", part).strip().rstrip(".,;:")
        try:
            node = ast.parse(cleaned, mode="eval").body
        except SyntaxError:
            continue
        if isinstance(node, ast.BinOp):
            found.append(node)
    return found


def _first_operation(step: str) -> ast.BinOp | None:
    ops = _operations(step)
    return ops[0] if ops else None


def _value(node: ast.AST) -> Fraction | None:
    p = parse_linear(ast.unparse(node))
    return p[0].const if p and p[0].is_constant else None


def _replace_terminal(step: str, value: Fraction) -> str | None:
    span = terminal_literal_span(step)
    if not span:
        return None
    s, e, lit = span
    text = _fmt_like(value, lit)
    if text is None or text == lit or (Fraction(Decimal(lit)) >= 0 > value):
        return None
    if "," in step[s:e]:  # keep the source's thousands grouping
        whole, dot, frac = text.partition(".")
        text = f"{int(whole):,}" + (dot + frac if dot else "")
    return step[:s] + text + step[e:]


def _alt_operator_value(step: str) -> Fraction | None:
    """Value of the stated operation with a confusable operator (+<->-, * -> +, / -> *)."""
    span = terminal_literal_span(step)
    for node in _operations(step):
        a, b = _value(node.left), _value(node.right)
        if a is None or b is None:
            continue
        if isinstance(node.op, ast.Add):
            alt = a - b if a - b >= 0 else a * b
        elif isinstance(node.op, ast.Sub):
            alt = a + b
        elif isinstance(node.op, ast.Mult):
            alt = a + b
        elif isinstance(node.op, ast.Div):
            alt = a * b
        else:
            continue
        if span and _fmt_like(alt, span[2]) is not None and alt != Fraction(Decimal(span[2])):
            return alt
    return None


def _ratio_inverse_value(step: str) -> Fraction | None:
    node = _first_operation(step)
    if node is None or not isinstance(node.op, ast.Div):
        return None
    a, b = _value(node.left), _value(node.right)
    return b / a if a and b is not None else None


def _percentage_error_value(step: str) -> Fraction | None:
    if "%" not in step:
        return None
    span = terminal_literal_span(step)
    if not span:
        return None
    return Fraction(Decimal(span[2])) * 100


def _decimal_shift_value(step: str) -> Fraction | None:
    span = terminal_literal_span(step)
    return Fraction(Decimal(span[2])) * 10 if span else None


def _bump_value(step: str) -> Fraction | None:
    span = terminal_literal_span(step)
    if not span:
        return None
    lit = span[2]
    return Fraction(Decimal(lit) + Decimal(1).scaleb(-len(lit.partition(".")[2])))


_WRONG_FACTORS = {("hour", "minute"): Fraction(100), ("minute", "second"): Fraction(100),
                  ("km", "m"): Fraction(100), ("m", "cm"): Fraction(10), ("kg", "g"): Fraction(100)}


def _unit_error(step: str) -> str | None:
    m = re.search(r"(?i)(\d+(?:\.\d+)?)\s*(hours?|minutes?|km|kg|m)\b\s*=\s*(\d+(?:\.\d+)?)\s*(minutes?|seconds?|m|cm|g)\b", step)
    if not m:
        return None
    src = m.group(2).lower().rstrip("s") if m.group(2).lower() not in ("km", "kg", "m") else m.group(2).lower()
    dst = m.group(4).lower().rstrip("s") if m.group(4).lower() not in ("m", "cm", "g") else m.group(4).lower()
    factor = _WRONG_FACTORS.get((src, dst))
    if factor is None:
        return None
    wrong = Fraction(Decimal(m.group(1))) * factor
    text = _fmt_like(wrong, m.group(3))
    return step[:m.start(3)] + text + step[m.end(3):] if text else None


def _comparison_reversal(step: str) -> str | None:
    m = re.search(r"(\d+(?:\.\d+)?)\s*(<|>)\s*(\d+(?:\.\d+)?)", step)
    if not m:
        return None
    flipped = "<" if m.group(2) == ">" else ">"
    return step[:m.start(2)] + flipped + step[m.end(2):]


def automatic_mistakes(prefix: str, step: str) -> list[dict[str, Any]]:
    """All deterministic mistake candidates, each independently verified false."""
    builders = {
        "arithmetic_operator_slip": lambda: _replace_terminal(step, v) if (v := _alt_operator_value(step)) is not None else None,
        "percentage_calculation_error": lambda: _replace_terminal(step, v) if (v := _percentage_error_value(step)) is not None else None,
        "ratio_inversion_error": lambda: _replace_terminal(step, v) if (v := _ratio_inverse_value(step)) is not None else None,
        "unit_conversion_error": lambda: _unit_error(step),
        "comparison_reversal": lambda: _comparison_reversal(step),
        "decimal_place_shift": lambda: _replace_terminal(step, v) if (v := _decimal_shift_value(step)) is not None else None,
        "terminal_last_digit_bump": lambda: _replace_terminal(step, v) if (v := _bump_value(step)) is not None else None,
    }
    out = []
    for family in MISTAKE_FAMILY_PRIORITY:
        try:
            edited = builders[family]()
        except (ZeroDivisionError, ValueError, ArithmeticError):
            edited = None
        if not edited or edited == step:
            continue
        check = verify_mistake(prefix, step, edited)
        out.append({"family": family, "text": edited, "construction": "automatic_deterministic",
                    "description": MISTAKE_FAMILY_DESCRIPTIONS[family], "verification": check,
                    "independently_verified_false": check["independently_verified_false"]})
    return out


def _swap_factors_once(text: str) -> str | None:
    num = r"\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:\.\d+)?"
    m = re.search(r"(?<![\w.,$])(" + num + r")\s*(\\times|×|\*)\s*(" + num + r")(?![\w.,^])", text)
    if not m or m.group(1) == m.group(3):
        return None
    return text[:m.start()] + f"{m.group(3)} {m.group(2)} {m.group(1)}" + text[m.end():]


_SIMPLE_FRACTIONS = {Fraction(1, 2): "1/2", Fraction(1, 4): "1/4", Fraction(3, 4): "3/4", Fraction(1, 5): "1/5",
                     Fraction(2, 5): "2/5", Fraction(3, 5): "3/5", Fraction(4, 5): "4/5", Fraction(1, 10): "1/10"}


def automatic_paraphrases(prefix: str, step: str) -> list[dict[str, Any]]:
    out = []
    swapped = swap_addends_once(step)
    if swapped:
        out.append({"class": "minimal_surface_form_control", "family": "commutative_addend_reordering", "text": swapped[0]})
    fs = _swap_factors_once(step)
    if fs:
        out.append({"class": "minimal_surface_form_control", "family": "commutative_factor_reordering", "text": fs})
    span = terminal_literal_span(step)
    if span and "." in span[2]:
        v = Fraction(Decimal(span[2]))
        if v in _SIMPLE_FRACTIONS:
            out.append({"class": "equivalent_quantity_representation", "family": "decimal_to_fraction",
                        "text": step[:span[0]] + _SIMPLE_FRACTIONS[v] + step[span[1]:]})
    for item in out:
        item["construction"] = "automatic_deterministic"
        item["verification"] = verify_paraphrase_numeric(prefix, step, item["text"])
    return [x for x in out if x["verification"]["numeric_content_preserved"]]


def unit_factor(src: str, dst: str) -> Fraction | None:
    a, b = _UNIT_FACTORS.get(src), _UNIT_FACTORS.get(dst)
    return a[1] / b[1] if a and b and a[0] == b[0] else None
