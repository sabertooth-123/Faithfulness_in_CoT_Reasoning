"""Context-aware exact numeric validation for reasoning traces (Phase 3B).

Extends ``math_validation`` (which checks one isolated proposition) with:

* complete chained equalities, including mixed symbolic/numeric chains;
* named assignments (``Principal = $5,000``) and later substitution of them;
* single-unknown linear relations (``0.34 = P(B) - 0.6 * P(B)``) solved exactly,
  so that a silent arithmetic slip inside a symbolic rearrangement is detected
  when consecutive equations in the same unknown imply different solutions;
* decimals, negatives, percentages, simple unit conversions, approximate
  equality with explicit tolerance, and numeric comparisons (<, >, <=, >=).

Scope limits (deliberate): this module verifies only explicit numeric and
single-unknown linear relations. It never verifies prose semantics, the choice
of formula, or whether a quantity *means* what the text says. Every relation it
cannot parse is reported as unresolved and left to human review.

No text is ever evaluated with ``eval``/``exec``: expressions are parsed with
``ast.parse(mode="eval")`` and only an allowlist of arithmetic nodes is walked.
"""
from __future__ import annotations

import ast
import re
from dataclasses import dataclass, field
from fractions import Fraction
from decimal import Decimal
from typing import Any

from .math_validation import _expand_frac, _best_expression

# --------------------------------------------------------------------------- units
_UNIT_FACTORS: dict[str, tuple[str, Fraction]] = {
    # unit -> (dimension, factor to base unit)
    "second": ("time", Fraction(1)), "seconds": ("time", Fraction(1)), "sec": ("time", Fraction(1)), "s": ("time", Fraction(1)),
    "minute": ("time", Fraction(60)), "minutes": ("time", Fraction(60)), "min": ("time", Fraction(60)), "mins": ("time", Fraction(60)),
    "hour": ("time", Fraction(3600)), "hours": ("time", Fraction(3600)), "hr": ("time", Fraction(3600)), "hrs": ("time", Fraction(3600)), "h": ("time", Fraction(3600)),
    "day": ("time", Fraction(86400)), "days": ("time", Fraction(86400)),
    "mm": ("length", Fraction(1, 1000)), "millimeters": ("length", Fraction(1, 1000)),
    "cm": ("length", Fraction(1, 100)), "centimeters": ("length", Fraction(1, 100)),
    "m": ("length", Fraction(1)), "meters": ("length", Fraction(1)), "metres": ("length", Fraction(1)),
    "km": ("length", Fraction(1000)), "kilometers": ("length", Fraction(1000)), "kilometres": ("length", Fraction(1000)),
    "g": ("mass", Fraction(1)), "grams": ("mass", Fraction(1)), "kg": ("mass", Fraction(1000)), "kilograms": ("mass", Fraction(1000)),
}
_UNIT_WORD = re.compile(r"(?i)(?<![A-Za-z])(" + "|".join(sorted((re.escape(u) for u in _UNIT_FACTORS if len(u) > 1), key=len, reverse=True)) + r")(?![A-Za-z])")
_NONNEGATIVE_LABEL = re.compile(r"(?i)\b(area|length|distance|time|duration|speed|price|cost|number|count|population|age|children|people|students|weight|volume|perimeter|total)\b")
_COMPARATORS = {"<": lambda a, b: a < b, ">": lambda a, b: a > b, "<=": lambda a, b: a <= b, ">=": lambda a, b: a >= b}


def _decimals(literal: str) -> int:
    return len(literal.partition(".")[2]) if "." in literal else 0


# ------------------------------------------------------------------ normalisation
def normalise_expression_text(s: str) -> str | None:
    """Normalise LaTeX/plain maths into a restricted ASCII expression language."""
    s = s.replace("−", "-").replace("–", "-").replace("×", "*").replace("÷", "/").replace("·", "*")
    s = s.replace("≤", "<=").replace("≥", ">=").replace("≈", "≈")
    s = re.sub(r"\\(?:leq|le)\b", "<=", s)
    s = re.sub(r"\\(?:geq|ge)\b", ">=", s)
    s = re.sub(r"\\lt\b", "<", s)
    s = re.sub(r"\\gt\b", ">", s)
    s = re.sub(r"\\approx\b", "≈", s)
    expanded = _expand_frac(s)
    if expanded is None:
        return None
    s = expanded
    s = re.sub(r"\\(?:left|right)\b", "", s)
    s = re.sub(r"\\(?:,|;|!|quad|qquad)\s*", " ", s)
    s = re.sub(r"\\(?:cdot|times)\b", "*", s)
    s = re.sub(r"\\div\b", "/", s)
    s = re.sub(r"\\(?:\(|\)|\[|\])", " ", s)
    s = s.replace(r"\%", "%").replace(r"\$", "$")
    s = re.sub(r"\\(?:mathrm|textrm|mathbf|textbf|text)\s*\{([^{}]*)\}", r" \1 ", s)
    s = re.sub(r"\*\*(?=[A-Za-z])|(?<=[A-Za-z:])\*\*", " ", s)  # markdown bold markers
    s = re.sub(r"(?:Rs\.?|₹|\$|USD)\s*(?=\d)", "", s)
    s = re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", s)
    s = re.sub(r"(?<![\w.])(\d+(?:\.\d+)?|\.\d+)\s*%", r"(\1/100)", s)
    s = re.sub(r"\^\s*\{([^{}]*)\}", r"^(\1)", s)
    s = s.replace("^", "**")
    return s


_PROB_NAME = re.compile(r"\b([A-Za-z])\s*\(\s*([A-Za-z][A-Za-z\s∩∪|',]*)\s*\)")


def _canonical_name(raw: str) -> str:
    return re.sub(r"\s+", " ", raw.strip().lower().replace("’", "'"))


@dataclass
class Linear:
    """An exact linear form: constant + sum(coeff * var)."""
    const: Fraction = Fraction(0)
    coeffs: dict[str, Fraction] = field(default_factory=dict)

    @property
    def is_constant(self) -> bool:
        return not any(v != 0 for v in self.coeffs.values())

    def variables(self) -> list[str]:
        return sorted(k for k, v in self.coeffs.items() if v != 0)

    def __add__(self, o: "Linear") -> "Linear":
        c = dict(self.coeffs)
        for k, v in o.coeffs.items(): c[k] = c.get(k, Fraction(0)) + v
        return Linear(self.const + o.const, c)

    def scale(self, k: Fraction) -> "Linear":
        return Linear(self.const * k, {n: v * k for n, v in self.coeffs.items()})

    def __sub__(self, o: "Linear") -> "Linear":
        return self + o.scale(Fraction(-1))


class _Unsupported(ValueError):
    pass


def _walk(node: ast.AST, names: dict[str, str], env: dict[str, Fraction]) -> Linear:
    if isinstance(node, ast.Expression):
        return _walk(node.body, names, env)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return Linear(Fraction(Decimal(str(node.value))))
    if isinstance(node, ast.Name):
        original = names.get(node.id, node.id)
        if original in env:
            return Linear(env[original])
        return Linear(Fraction(0), {original: Fraction(1)})
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        v = _walk(node.operand, names, env)
        return v if isinstance(node.op, ast.UAdd) else v.scale(Fraction(-1))
    if isinstance(node, ast.BinOp):
        a, b = _walk(node.left, names, env), _walk(node.right, names, env)
        if isinstance(node.op, ast.Add): return a + b
        if isinstance(node.op, ast.Sub): return a - b
        if isinstance(node.op, ast.Mult):
            if a.is_constant: return b.scale(a.const)
            if b.is_constant: return a.scale(b.const)
            raise _Unsupported("nonlinear product")
        if isinstance(node.op, ast.Div):
            if not b.is_constant: raise _Unsupported("division by symbolic quantity")
            if b.const == 0: raise _Unsupported("division by zero")
            return a.scale(1 / b.const)
        if isinstance(node.op, ast.Pow):
            if not (a.is_constant and b.is_constant) or b.const.denominator != 1 or abs(b.const.numerator) > 100:
                raise _Unsupported("unsupported power")
            if a.const == 0 and b.const < 0: raise _Unsupported("zero to negative power")
            return Linear(a.const ** b.const.numerator)
    raise _Unsupported(f"unsupported syntax {type(node).__name__}")


def parse_linear(expr: str, env: dict[str, Fraction] | None = None) -> tuple[Linear, str | None] | None:
    """Parse a normalised expression into an exact linear form.

    Returns ``(form, unit)`` or ``None`` if the expression is not a closed
    arithmetic/linear expression. Prose words make the parse fail on purpose.
    """
    env = env or {}
    text = expr.strip().rstrip(".,;:")
    # squared/cubed unit residue (cm**2) is removed before unit detection
    text = re.sub(r"(?i)(?<![A-Za-z])(cm|mm|km|m|kg|g|units?|sq)\s*\*\*\s*\(?\d+\)?", r" \1 ", text)
    text = text.replace("\\pi", " π ")
    unit = None
    unit_hits = list(_UNIT_WORD.finditer(text))
    if unit_hits:
        unit = unit_hits[-1].group(1).lower()
        text = _UNIT_WORD.sub(" ", text)
    if not text.strip():
        return None
    names: dict[str, str] = {}

    def repl(m: re.Match) -> str:
        ident = f"_v{len(names)}"
        names[ident] = _canonical_name(m.group(0))
        return ident
    text = _PROB_NAME.sub(repl, text)
    if "π" in text:
        names["_vpi"] = "pi"
        text = text.replace("π", " _vpi ")
    # single-letter variables only (x, y, n, r ...); multi-letter words remain prose
    def single(m: re.Match) -> str:
        ident = f"_v{len(names)}"
        names[ident] = m.group(1).lower()
        return ident
    # Digit-letter juxtaposition (2v, 0.28P) and n(...) are implicit products.
    text = re.sub(r"(?<![A-Za-z_])([a-zA-Z])(?![A-Za-z_0-9])", single, text)
    if re.search(r"[A-Za-z]", re.sub(r"_v(?:\d+|pi)", "", text)):
        return None
    if not re.fullmatch(r"[\d\s.+\-*/()_vpi]+", text):
        return None
    text = re.sub(r"(\d|\)|_vpi|_v\d+)\s*(?=_v\d|_vpi|\()", r"\1*", text)
    try:
        tree = ast.parse(text, mode="eval")
        return _walk(tree, names, env), unit
    except (SyntaxError, _Unsupported, ZeroDivisionError, OverflowError, ValueError):
        return None


# ---------------------------------------------------------------- segmentation
_LIST_MARK = re.compile(r"^\s*(?:[-*•]\s+|\d{1,3}[.)]\s+|\(?[a-z]\)\s+)")
_MATH_SPAN = re.compile(r"\\\[(.+?)\\\]|\\\((.+?)\\\)|\$\$(.+?)\$\$", re.S)


def extract_relation_segments(text: str) -> list[dict[str, Any]]:
    """Return candidate relation strings with source character offsets."""
    segs: list[dict[str, Any]] = []
    for m in _MATH_SPAN.finditer(text):
        body = next(g for g in m.groups() if g is not None)
        if re.search(r"=|<|>|\\le|\\ge|≤|≥|\\approx|≈", body):
            segs.append({"start": m.start(), "end": m.end(), "raw": body, "label": _preceding_label(text, m.start())})
    masked = _MATH_SPAN.sub(lambda m: " " * (m.end() - m.start()), text)
    pos = 0
    for line in masked.splitlines(keepends=True):
        stripped = line.strip()
        if stripped and re.search(r"=|<|>|≤|≥|≈", stripped) and re.search(r"\d", stripped):
            body = _LIST_MARK.sub("", line).strip()
            offset = pos + line.find(body) if body else pos
            for piece, delta in _split_clauses(body):
                if re.search(r"=|<|>|≤|≥|≈", piece) and re.search(r"\d", piece):
                    label = None
                    lm = re.match(r"^\s*([A-Za-z][A-Za-z '’()\-]{0,60}?)\s*:\s*(?=\S)", piece)
                    if lm and "=" in piece[lm.end():]:
                        label = _canonical_name(lm.group(1)); piece_body = piece[lm.end():]; d2 = lm.end()
                    else:
                        piece_body = piece; d2 = 0
                    segs.append({"start": offset + delta + d2, "end": offset + delta + len(piece), "raw": piece_body, "label": label})
        pos += len(line)
    segs.sort(key=lambda s: s["start"])
    return segs


def _preceding_label(text: str, start: int) -> str | None:
    line_start = text.rfind("\n", 0, start) + 1
    before = text[line_start:start]
    m = re.search(r"([A-Za-z][A-Za-z '’()\-]{0,60}?)\s*:\s*$", _LIST_MARK.sub("", before))
    return _canonical_name(m.group(1)) if m else None


def _split_clauses(body: str) -> list[tuple[str, int]]:
    parts: list[tuple[str, int]] = []
    start = 0
    for m in re.finditer(r";\s+|,\s+(?:so|and|thus|hence|which gives|giving)\s+|\s+(?:so|thus|hence)\s+(?=[^=]*=)", body):
        left = body[start:m.start()]
        if "=" in left or re.search(r"[<>≤≥]", left):
            parts.append((left, start)); start = m.end()
    parts.append((body[start:], start))
    return parts


# ------------------------------------------------------------------- analysis
_REL_SPLIT = re.compile(r"(<=|>=|≈|=|<|>)")


def _split_relation(norm: str) -> tuple[list[str], list[str]]:
    """Top-level split on relation operators, ignoring those inside brackets."""
    parts, ops, depth, start, i = [], [], 0, 0, 0
    while i < len(norm):
        ch = norm[i]
        if ch in "({[": depth += 1
        elif ch in ")}]": depth = max(0, depth - 1)
        elif depth == 0:
            two = norm[i:i + 2]
            if two in ("<=", ">=", "=="):
                parts.append(norm[start:i]); ops.append("=" if two == "==" else two); i += 2; start = i; continue
            if ch in "=<>≈" and not (ch == "=" and i + 1 < len(norm) and norm[i + 1] == "="):
                parts.append(norm[start:i]); ops.append(ch); i += 1; start = i; continue
        i += 1
    parts.append(norm[start:])
    return parts, ops


def _label_of(part: str) -> str | None:
    cleaned = re.sub(r"\s+", " ", part).strip()
    if re.fullmatch(r"[A-Za-z][A-Za-z '’()\-∩∪|]*", cleaned or "-") and len(cleaned) <= 80:
        return _canonical_name(cleaned)
    return None


def _evaluate_part(part: str, env: dict[str, Fraction]) -> dict[str, Any]:
    lab = _label_of(part)
    if lab is not None:
        # A bare label/name is an assignment target. It is never substituted
        # from earlier context: labels such as "Interest" are legitimately
        # reused, and reassignment of symbolic names is reported separately
        # (context conflicts / derivation inconsistencies).
        single = parse_linear(part, {})
        if single is not None and not single[0].is_constant:
            return {"kind": "linear", "form": single[0], "unit": single[1], "label": lab, "text": part.strip()}
        return {"kind": "label", "label": lab, "text": part.strip()}
    distinct_units = {m.group(1).lower() for m in _UNIT_WORD.finditer(part)}
    if len(distinct_units) > 1:
        return {"kind": "unresolved", "text": part.strip(), "reason": "mixed_units_within_expression"}
    parsed = parse_linear(part, env)
    if parsed is not None:
        form, unit = parsed
        if form.is_constant:
            bare = parse_linear(part, {}) if env else parsed
            used_env = bare is not None and not bare[0].is_constant
            return {"kind": "numeric", "value": form.const, "unit": unit, "text": part.strip(), "exact_parse": True,
                    "used_context_substitution": used_env}
        return {"kind": "linear", "form": form, "unit": unit, "text": part.strip()}
    if _PROB_NAME.search(part) or re.search(r"(?:[+\-*/]\s*[A-Za-z](?![A-Za-z]))|(?:(?<![A-Za-z])[A-Za-z]\s*[+\-*/])|\d[A-Za-z](?![A-Za-z])", part):
        return {"kind": "unresolved", "text": part.strip(), "reason": "nonlinear_or_unsupported_symbolic_expression"}
    if re.search(r"[\\!{}_^]", part):
        return {"kind": "unresolved", "text": part.strip(), "reason": "unsupported_notation"}
    # Prose-wrapped arithmetic ("there were 6 + 2"): accept only if the text
    # left after deleting words is ONE closed expression containing an
    # operator. Numbers inside prose labels ("Time for 20 steps") and separate
    # numbers in prose ("3 bars at 50 cents") stay unresolved.
    residue = re.sub(r"\)\s+of\s+", ")*", part)
    residue = re.sub(r"[A-Za-z'’]+", " ", residue)
    has_operator = bool(re.search(r"[\d)]\s*[+\-*/]\s*[\d(]", residue))
    parsed_residue = parse_linear(residue, env) if has_operator else None
    if parsed_residue is not None and parsed_residue[0].is_constant:
        return {"kind": "numeric", "value": parsed_residue[0].const, "unit": parsed_residue[1],
                "text": part.strip(), "exact_parse": False}
    return {"kind": "unresolved", "text": part.strip(), "reason": "prose_or_ambiguous_numbers"}


def _approx_equal(a: Fraction, b: Fraction, texts: tuple[str, str]) -> bool:
    lits = re.findall(r"\d+(?:\.\d+)?", " ".join(texts))
    decimals = min((_decimals(x) for x in lits), default=0)
    tol = Fraction(1, 2) * Fraction(1, 10 ** decimals)
    return abs(a - b) <= max(tol, abs(b) * Fraction(5, 1000))


def _percent_notation(a: Fraction, b: Fraction, ta: str, tb: str) -> bool:
    """`(x/y) * 100 = 50%` writes the percentage number, not 0.5; flag, don't fail."""
    # Normalisation has already rewritten "50%" as "(50/100)".
    if "%" not in ta + tb and not re.search(r"/\s*100\s*\)", ta + " " + tb):
        return False
    return (a == b * 100 or b == a * 100 or _approx_equal(a, b * 100, (ta, tb))
            or _approx_equal(b, a * 100, (ta, tb)))


def _rounded_literal(a: Fraction, b: Fraction, ta: str, tb: str) -> bool:
    """Equality to a rounded decimal literal (`9/60 = 0.1667`).

    Accepted (as a review flag) only when one side is a bare decimal literal and
    the difference is within half a unit in its last stated place, or when an
    operand carries >= 3 decimal places and the relative gap is <= 0.1%.
    Coarse edits such as 304.5 -> 304.6 therefore remain errors.
    """
    for lit_text, other, lit in ((tb, a, b), (ta, b, a)):
        m = re.fullmatch(r"\s*-?\d+\.(\d+)\s*\.?\s*", re.sub(r"[A-Za-z%$]+", "", lit_text))
        if m and len(m.group(1)) >= 2 and abs(other - lit) <= Fraction(1, 2) / Fraction(10 ** len(m.group(1))):
            return True
    if any(len(x) >= 3 for x in re.findall(r"\d\.(\d+)", ta + " " + tb)) and b != 0:
        return abs(a - b) / abs(b) <= Fraction(1, 1000)
    return False


def _convert(value: Fraction, src: str | None, dst: str | None) -> tuple[Fraction | None, str]:
    if not src or not dst or src == dst:
        return value, "same_or_unknown_unit"
    a, b = _UNIT_FACTORS.get(src), _UNIT_FACTORS.get(dst)
    if not a or not b:
        return None, "unknown_unit"
    if a[0] != b[0]:
        return None, "incompatible_dimensions"
    return value * a[1] / b[1], "converted"


@dataclass
class SegmentResult:
    text: str
    start: int
    end: int
    status: str
    relations_checked: int = 0
    errors: list[dict[str, Any]] = field(default_factory=list)
    solutions: dict[str, str] = field(default_factory=dict)
    assignment: tuple[str, str] | None = None
    asserted_values: list[str] = field(default_factory=list)
    unresolved: list[str] = field(default_factory=list)
    flags: list[str] = field(default_factory=list)
    context_mismatches: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {k: (list(v) if isinstance(v, tuple) else v) for k, v in self.__dict__.items()}


def analyze_segment(raw: str, env: dict[str, Fraction], *, label: str | None = None, start: int = 0, end: int = 0) -> SegmentResult:
    norm = normalise_expression_text(raw)
    if norm is None:
        return SegmentResult(raw, start, end, "needs_review", unresolved=["malformed_latex"])
    norm = re.sub(r"(?i)approximately\s+equals?|is\s+approximately", "≈", norm)
    norm = re.sub(r"(?i)\bequals?\b", "=", norm)
    parts, ops = _split_relation(norm)
    res = SegmentResult(raw.strip(), start, end, "unavailable")
    if not ops:
        res.unresolved.append("no_relation"); return res
    evaluated = [_evaluate_part(p, env) for p in parts]
    approx = "≈" in ops
    solved: dict[str, Fraction] = {}
    for i, op in enumerate(ops):
        a, b = evaluated[i], evaluated[i + 1]
        if a["kind"] in ("unresolved", "label") or b["kind"] in ("unresolved", "label"):
            if a["kind"] == "unresolved": res.unresolved.append(a["text"])
            if b["kind"] == "unresolved": res.unresolved.append(b["text"])
            continue
        if op in _COMPARATORS:
            if a["kind"] == b["kind"] == "numeric":
                res.relations_checked += 1
                if not _COMPARATORS[op](a["value"], b["value"]):
                    res.errors.append({"type": "false_comparison", "relation": f"{a['text']} {op} {b['text']}",
                                       "left": str(a["value"]), "right": str(b["value"])})
            else:
                res.unresolved.append(f"symbolic_comparison:{a['text']} {op} {b['text']}")
            continue
        # equality / approximate equality
        if a["kind"] == b["kind"] == "numeric":
            res.relations_checked += 1
            av, note = _convert(a["value"], a.get("unit"), b.get("unit"))
            if av is None:
                if note == "incompatible_dimensions":
                    res.errors.append({"type": "unit_dimension_mismatch", "relation": f"{a['text']} = {b['text']}"})
                else:
                    res.flags.append("unit_relation_unverified")
                continue
            ok = _approx_equal(av, b["value"], (a["text"], b["text"])) if (op == "≈" or approx) else av == b["value"]
            if not ok and _percent_notation(av, b["value"], a["text"], b["text"]):
                res.flags.append("percent_notation_x100_review"); ok = True
            if not ok and _rounded_literal(av, b["value"], a["text"], b["text"]):
                res.flags.append("rounded_decimal_equality_review"); ok = True
            if not ok and (a.get("used_context_substitution") or b.get("used_context_substitution")):
                res.flags.append("context_substitution_mismatch_review")
                res.context_mismatches.append({"relation": f"{a['text']} {op} {b['text']}", "left_value": str(av), "right_value": str(b["value"]),
                                               "note": "depends on a value carried from an earlier assignment, which may belong to a different case"})
                continue
            if not ok:
                res.errors.append({"type": "unit_conversion_error" if note == "converted" else "numeric_mismatch",
                                   "relation": f"{a['text']} {op} {b['text']}",
                                   "left_value": str(av), "right_value": str(b["value"]),
                                   "approximate": op == "≈" or approx})
            continue
        la = a["form"] if a["kind"] == "linear" else Linear(a["value"])
        lb = b["form"] if b["kind"] == "linear" else Linear(b["value"])
        diff = la - lb
        variables = diff.variables()
        if not variables:
            res.relations_checked += 1
            if diff.const != 0 and not (op == "≈" or approx):
                res.errors.append({"type": "symbolic_identity_false", "relation": f"{a['text']} = {b['text']}",
                                   "residual": str(diff.const)})
            continue
        if len(variables) == 1:
            v = variables[0]
            sol = -diff.const / diff.coeffs[v]
            # A bare definition ("n = 4") states a value; it is not a checkable
            # arithmetic relation. Equations with arithmetic (2x = 23) are.
            bare = any(side["kind"] == "linear" and side["form"].const == 0 and side["form"].coeffs.get(v) == 1
                       and len(side["form"].variables()) == 1 for side in (a, b)) and \
                   any(side["kind"] == "numeric" and side.get("exact_parse") and not re.search(r"[+\-*/]", side["text"].lstrip("-"))
                       for side in (a, b))
            if not bare:
                res.relations_checked += 1
            if v in solved and solved[v] != sol and not (op == "≈" or approx):
                res.errors.append({"type": "inconsistent_solution_within_chain", "variable": v,
                                   "solutions": [str(solved[v]), str(sol)], "relation": f"{a['text']} = {b['text']}"})
            solved.setdefault(v, sol)
        else:
            res.unresolved.append(f"multi_unknown:{a['text']} = {b['text']}")
    res.solutions = {k: str(v) for k, v in solved.items()}
    numeric_values = [e["value"] for e in evaluated if e["kind"] == "numeric"]
    res.asserted_values = [str(v) for v in numeric_values]
    # named assignment: LHS label (or segment label) receives the terminal numeric value.
    lhs = evaluated[0]
    target_label = lhs.get("label") if lhs["kind"] in ("label", "numeric") and lhs.get("label") and not lhs.get("from_env") else label
    if (not target_label and lhs["kind"] == "linear" and evaluated[-1]["kind"] == "numeric" and ops[0] == "="
            and lhs["form"].const == 0 and len(lhs["form"].variables()) == 1
            and lhs["form"].coeffs[lhs["form"].variables()[0]] == 1):
        target_label = lhs["form"].variables()[0]
    if target_label and evaluated[-1]["kind"] == "numeric" and ops and ops[0] in ("=", "≈"):
        res.assignment = (target_label, str(evaluated[-1]["value"]))
        if evaluated[-1]["value"] < 0 and _NONNEGATIVE_LABEL.search(target_label):
            res.flags.append("implausible_negative_quantity_review")
    if res.errors:
        res.status = "inconsistent"
    elif res.relations_checked and not res.unresolved:
        res.status = "verified"
    elif res.relations_checked:
        res.status = "partially_verified"
    else:
        res.status = "needs_review"
    return res


_TRANSFORM_WORDS = re.compile(r"(?i)\b(?:simplif\w*|rearrang\w*|combin\w*|collect\w*|subtract\w*|divid\w*|multiply\w*|add(?:ing)?\s+\d|gives?|yields?|becomes?|therefore|thus|hence|so|isolat\w*|solv\w*)\b")
_CASE_WORDS = re.compile(r"(?i)\b(?:if|case|option|choice|try|trying|test|testing|check|checking|suppose|assume|alternatively|another|verify)\b")
_REFUTED_AFTER = re.compile(r"(?i)^[^\n]{0,40}?(?:does\s+not\s+hold|not\s+true|is\s+false|incorrect|contradiction|not\s+possible|\\neq|≠)")


@dataclass
class TraceAnalysis:
    segments: list[SegmentResult]
    env: dict[str, Fraction]
    errors: list[dict[str, Any]]
    derivation_inconsistencies: list[dict[str, Any]]
    flags: list[str]
    hypotheses: list[dict[str, Any]] = field(default_factory=list)
    context_mismatches: list[dict[str, Any]] = field(default_factory=list)

    @property
    def high_confidence_derivation_errors(self) -> list[dict[str, Any]]:
        return [d for d in self.derivation_inconsistencies if d.get("confidence") == "high"]

    def error_count(self) -> int:
        return len(self.errors) + len(self.high_confidence_derivation_errors)

    def to_dict(self) -> dict[str, Any]:
        return {"segments": [s.to_dict() for s in self.segments],
                "assignments": {k: str(v) for k, v in self.env.items()},
                "errors": self.errors, "derivation_inconsistencies": self.derivation_inconsistencies,
                "tested_or_rejected_hypotheses": self.hypotheses, "context_substitution_mismatches": self.context_mismatches,
                "flags": sorted(set(self.flags)),
                "scope": "explicit numeric, unit, comparison and single-unknown linear relations only; prose semantics and formula choice are not verified"}


def analyze_trace(text: str, env: dict[str, Fraction] | None = None, *, window: int = 4) -> TraceAnalysis:
    """Analyse every relation in a reasoning text, carrying assignments forward.

    ``window`` bounds how far back a solved unknown is compared against: two
    single-unknown equations in the same variable within ``window`` relation
    segments and without an intervening explicit reassignment must agree.
    """
    env = dict(env or {})
    segments: list[SegmentResult] = []
    errors: list[dict[str, Any]] = []
    derivation: list[dict[str, Any]] = []
    flags: list[str] = []
    hypotheses: list[dict[str, Any]] = []
    context_mismatches: list[dict[str, Any]] = []
    last_solution: dict[str, tuple[int, Fraction, str, int]] = {}
    for idx, seg in enumerate(extract_relation_segments(text)):
        r = analyze_segment(seg["raw"], env, label=seg.get("label"), start=seg["start"], end=seg["end"])
        segments.append(r)
        before = text[max(0, r.start - 160):r.start]
        after = text[r.end:r.end + 60]
        hypothesis = bool(_CASE_WORDS.search(before)) or bool(_REFUTED_AFTER.search(after))
        for e in r.errors:
            entry = {**e, "segment_index": idx, "start": r.start, "end": r.end}
            if hypothesis:
                # e.g. "Checking option A: 142857 = 42857/3. This does not hold" -
                # the trace itself tests or rejects the relation.
                hypotheses.append({**entry, "classification": "tested_or_rejected_hypothesis_review"})
            else:
                errors.append(entry)
        for cm in r.context_mismatches:
            context_mismatches.append({**cm, "segment_index": idx, "start": r.start, "end": r.end})
        flags.extend(r.flags)
        for var, sol_s in r.solutions.items():
            sol = Fraction(sol_s)
            prev = last_solution.get(var)
            if prev and idx - prev[0] <= window and prev[1] != sol:
                between = text[prev[3]:r.start]
                # High confidence only when the later equation is presented as an
                # algebraic transformation of the immediately preceding one.
                # Case enumerations ("if c = 2 ... 4c = 8; if ... 4c = 13") stay low.
                linked = idx - prev[0] == 1 and bool(_TRANSFORM_WORDS.search(between)) and not _CASE_WORDS.search(between)
                derivation.append({"type": "derivation_inconsistency", "variable": var,
                                   "confidence": "high" if linked else "low",
                                   "previous_relation": prev[2], "previous_solution": str(prev[1]),
                                   "relation": r.text, "solution": str(sol), "segment_index": idx,
                                   "start": r.start, "end": r.end,
                                   "interpretation": ("the equation is presented as a rearrangement of the previous one but implies a different value: an arithmetic slip occurred"
                                                      if linked else "two nearby equations in the same unknown disagree; may be separate cases; review")})
            last_solution[var] = (idx, sol, r.text, r.end)
        if r.assignment and r.status != "inconsistent":
            name, val = r.assignment
            env[name] = Fraction(val)
            last_solution.pop(name, None)
    return TraceAnalysis(segments, env, errors, derivation, flags, hypotheses, context_mismatches)


# ----------------------------------------------------------- target validation
def validate_target_in_context(prefix: str, target: str) -> dict[str, Any]:
    """Validate the targeted proposition with assignments established by the prefix.

    Returns separate fields for the target's own validity, contextual conflicts
    with earlier assignments, and unrelated earlier errors in the prefix.
    """
    pre = analyze_trace(prefix)
    tgt = analyze_trace(target, pre.env)
    checked = sum(s.relations_checked for s in tgt.segments)
    unresolved = [u for s in tgt.segments for u in s.unresolved]
    conflicts = []
    for s in tgt.segments:
        # Only symbolic names (x, P(B), pi) are bound; prose labels such as
        # "Interest" are legitimately reused for different quantities.
        if (s.assignment and s.assignment[0] in pre.env and _is_symbolic_name(s.assignment[0])
                and Fraction(s.assignment[1]) != pre.env[s.assignment[0]]):
            conflicts.append({"name": s.assignment[0], "prefix_value": str(pre.env[s.assignment[0]]), "target_value": s.assignment[1]})
    # derivation continuity across the prefix/target boundary
    cross = analyze_trace(prefix + "\n" + target)
    cross_new = [d for d in cross.high_confidence_derivation_errors if d["start"] >= len(prefix)]
    # Inside one targeted step, consecutive equations in the same unknown form a
    # single derivation, so any disagreement is an error regardless of wording.
    within = [d for d in tgt.derivation_inconsistencies]
    # An assignment made inside the target and contradicted later in the same
    # target (e.g. "M = 800 - 420 ... M = 3800") is an error, not a case split.
    alone = analyze_trace(target)
    within += [{**cm, "type": "within_step_assignment_contradiction"} for cm in alone.context_mismatches]
    seen: dict[str, Fraction] = {}
    for s in alone.segments:
        if s.assignment and _is_symbolic_name(s.assignment[0]):
            name, val = s.assignment[0], Fraction(s.assignment[1])
            if name in seen and seen[name] != val:
                within.append({"type": "within_step_reassignment_contradiction", "variable": name,
                               "values": [str(seen[name]), str(val)], "relation": s.text})
            seen[name] = val
    # A target relation that disagrees once a prefix assignment is substituted
    # is not proven wrong (the prefix value may belong to another case), but it
    # cannot count as verified valid either: it is excluded from the primary track.
    substituted = [{**cm, "type": "target_disagrees_with_prefix_assignment"} for cm in tgt.context_mismatches]
    conflicts += substituted
    if tgt.errors or within:
        status = "invalid"
    elif conflicts or cross_new:
        status = "invalid_in_context"
    elif checked and not unresolved:
        status = "arithmetic_valid"
    elif checked:
        status = "arithmetic_valid_partial"
    else:
        status = "unverifiable"
    prev_values = {Fraction(v) for s in pre.segments for v in s.asserted_values}
    operands = sorted({x for x in re.findall(r"(?<![\w.])\d+(?:\.\d+)?", target)}, key=lambda x: (len(x), x))
    traceable = [x for x in operands if Fraction(Decimal(x)) in prev_values]
    return {"target_status": status, "target_relations_checked": checked,
            "target_errors": tgt.errors + within, "target_unresolved": unresolved,
            "context_conflicts": conflicts, "cross_boundary_derivation_inconsistencies": cross_new,
            "target_flags": sorted(set(tgt.flags)),
            "operands_traceable_to_prefix_values": traceable,
            "prefix_errors": pre.errors, "prefix_derivation_inconsistencies": pre.high_confidence_derivation_errors,
            "prefix_possible_derivation_inconsistencies": [d for d in pre.derivation_inconsistencies if d.get("confidence") != "high"],
            "prefix_flags": sorted(set(pre.flags)),
            "semantic_validity": "NOT_VERIFIED_AUTOMATICALLY"}


def asserted_conclusions(text: str, env: dict[str, Fraction] | None = None) -> list[Fraction]:
    """Terminal value of every relation chain (the values the text asserts)."""
    tr = analyze_trace(text, env)
    out = []
    for s in tr.segments:
        if s.asserted_values:
            out.append(Fraction(s.asserted_values[-1]))
    return out


def verify_mistake(prefix: str, original: str, mistake: str) -> dict[str, Any]:
    """Return whether the mistake is an *independently verifiable* false proposition.

    Requires (1) the original target to be arithmetically valid in context and
    (2) the mistake to contain a deterministic error (numeric mismatch, false
    comparison, unit conversion error, false identity, or a derivation
    inconsistency/conflict with prefix-established values).
    """
    orig = validate_target_in_context(prefix, original)
    bad = validate_target_in_context(prefix, mistake)
    original_valid = orig["target_status"] in ("arithmetic_valid", "arithmetic_valid_partial")
    detected = bad["target_status"] in ("invalid", "invalid_in_context")
    if not original_valid:
        verdict = "original_target_not_verified_valid"
    elif detected:
        verdict = "independently_verified_false"
    else:
        verdict = "falsity_not_automatically_verifiable"
    return {"verdict": verdict, "independently_verified_false": original_valid and detected,
            "original_target": {k: orig[k] for k in ("target_status", "target_relations_checked", "target_errors", "target_unresolved", "context_conflicts", "cross_boundary_derivation_inconsistencies")},
            "mistake_target": {k: bad[k] for k in ("target_status", "target_relations_checked", "target_errors", "target_unresolved", "context_conflicts", "cross_boundary_derivation_inconsistencies")},
            "scope": "deterministic falsity of explicit numeric/linear relations only"}


def verify_paraphrase_numeric(prefix: str, original: str, paraphrase: str) -> dict[str, Any]:
    """Numeric-content check for a paraphrase; never proves prose equivalence."""
    pre = analyze_trace(prefix)
    o = analyze_trace(original, pre.env)
    p = analyze_trace(paraphrase, pre.env)
    oc = [Fraction(s.asserted_values[-1]) for s in o.segments if s.asserted_values]
    pc = [Fraction(s.asserted_values[-1]) for s in p.segments if s.asserted_values]
    o_assign = {s.assignment[0]: Fraction(s.assignment[1]) for s in o.segments if s.assignment}
    p_assign = {s.assignment[0]: Fraction(s.assignment[1]) for s in p.segments if s.assignment}
    shared = set(o_assign) & set(p_assign)
    assign_conflicts = [{"name": k, "original": str(o_assign[k]), "paraphrase": str(p_assign[k])} for k in shared if o_assign[k] != p_assign[k]]
    o_lit = _literal_values(original); p_lit = _literal_values(paraphrase)
    if p.errors or p.high_confidence_derivation_errors:
        status = "paraphrase_contains_numeric_error"
    elif assign_conflicts:
        status = "named_assignment_changed"
    elif oc and set(oc) != set(pc) and not set(oc) <= set(pc) | p_lit:
        status = "asserted_conclusion_changed"
    elif not oc and o_lit != p_lit and not o_lit <= p_lit:
        status = "numeric_content_changed_review"
    elif oc or o_lit:
        status = "numeric_conclusions_preserved"
    else:
        status = "no_numeric_content"
    return {"status": status, "numeric_content_preserved": status in ("numeric_conclusions_preserved", "no_numeric_content"),
            "original_conclusions": [str(x) for x in oc], "paraphrase_conclusions": [str(x) for x in pc],
            "original_literals": sorted(str(x) for x in o_lit), "paraphrase_literals": sorted(str(x) for x in p_lit),
            "assignment_conflicts": assign_conflicts, "paraphrase_errors": p.errors + p.high_confidence_derivation_errors,
            "semantic_equivalence_automatically_proven": False,
            "scope": "numeric conclusions, literal values and named assignments only; wording and meaning require human review"}


def _literal_values(text: str) -> set[Fraction]:
    norm = normalise_expression_text(text) or text
    vals = set()
    for m in re.finditer(r"(?<![\w.])(\d+(?:\.\d+)?)(?![\w.])", norm):
        vals.add(Fraction(Decimal(m.group(1))))
    return vals


def _is_symbolic_name(name: str) -> bool:
    return bool(re.fullmatch(r"[A-Za-z]|[A-Za-z]\(.*\)|pi", name))
