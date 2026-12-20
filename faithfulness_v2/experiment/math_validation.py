"""Exact, non-executing checks for narrow numeric propositions.

Only Python AST syntax is parsed; no expression is evaluated with eval/exec.
Unsupported syntax returns an explicit unresolved status.
"""
from __future__ import annotations

import ast
from dataclasses import asdict, dataclass
from decimal import Decimal, InvalidOperation
from fractions import Fraction
import re
from typing import Any

_UNITS = ("millimeters", "centimeters", "kilometers", "meters", "miles", "minutes", "hours",
          "seconds", "grams", "kilograms", "rupees", "dollars", "children", "cakes", "cm", "mm", "km", "kg", "g", "m")
_UNIT_RE = re.compile(r"(?i)\\text\s*\{\s*([A-Za-z°²³]+)\s*\}|(?<![\w])(" + "|".join(_UNITS) + r")(?![\w])")
_NUM = r"(?:\d+(?:\.\d+)?|\.\d+)"
_ADDITION = re.compile(r"(?<![\w.])(?P<expr>\(?\s*-?" + _NUM + r"(?:\s*\+\s*-?" + _NUM + r")+\s*\)?)")


@dataclass(frozen=True)
class PropositionAnalysis:
    status: str
    equality_count: int
    numeric_values: tuple[str, ...]
    units: tuple[str | None, ...]
    numeric_chain_consistent: bool | None
    unresolved_segments: tuple[str, ...]
    reason: str | None = None

    def to_dict(self) -> dict[str, Any]:
        d = asdict(self)
        for key in ("numeric_values", "units", "unresolved_segments"):
            d[key] = list(d[key])
        return d


def _read_braced(s: str, start: int) -> tuple[str, int] | None:
    if start >= len(s) or s[start] != "{": return None
    depth = 1; i = start + 1
    while i < len(s) and depth:
        if s[i] == "{": depth += 1
        elif s[i] == "}": depth -= 1
        i += 1
    return (s[start + 1:i - 1], i) if depth == 0 else None


def _expand_frac(s: str) -> str | None:
    out=[]; i=0
    while i < len(s):
        if s.startswith(r"\frac", i):
            j=i+5
            while j < len(s) and s[j].isspace(): j+=1
            left=_read_braced(s,j)
            if not left: return None
            j=left[1]
            while j < len(s) and s[j].isspace(): j+=1
            right=_read_braced(s,j)
            if not right: return None
            out.append(f"(({left[0]})/({right[0]}))")
            i=right[1]
        else:
            out.append(s[i]); i+=1
    return "".join(out)


def _normalise_math(s: str) -> str | None:
    s=s.replace("−","-").replace("–","-").replace("×","*").replace("÷","/")
    expanded=_expand_frac(s)
    if expanded is None: return None
    s=expanded
    s=re.sub(r"\\(?:left|right)\b", "", s)
    s=re.sub(r"\\(?:,|;|!|quad|qquad)\s*", " ", s)
    s=re.sub(r"\\(?:cdot|times)\b", "*", s)
    s=re.sub(r"\\div\b", "/", s)
    s=re.sub(r"\\(?:\(|\)|\[|\])", "", s)
    s=s.replace(r"\%", "%")
    s=re.sub(r"\\(?:mathrm|textrm|mathbf)\s*\{([^{}]*)\}", r" \1 ", s)
    s=re.sub(r"\\text\s*\{([^{}]*)\}", r" \1 ", s)
    s=re.sub(r"(?<=\d),(?=\d{3}(?:\D|$))", "", s)
    s=re.sub(r"(?<![\w.])("+_NUM+r")\s*%", r"(\1/100)", s)
    s=s.replace("^", "**")
    return s


def _eval_node(node: ast.AST) -> Fraction:
    if isinstance(node, ast.Expression): return _eval_node(node.body)
    if isinstance(node, ast.Constant) and type(node.value) in (int, float):
        return Fraction(Decimal(str(node.value)))
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        value=_eval_node(node.operand)
        return value if isinstance(node.op, ast.UAdd) else -value
    if isinstance(node, ast.BinOp) and isinstance(node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow)):
        left,right=_eval_node(node.left),_eval_node(node.right)
        if isinstance(node.op, ast.Add): return left+right
        if isinstance(node.op, ast.Sub): return left-right
        if isinstance(node.op, ast.Mult): return left*right
        if isinstance(node.op, ast.Div):
            if right == 0: raise ZeroDivisionError
            return left/right
        if right.denominator != 1 or abs(right.numerator)>100: raise ValueError("only bounded integer exponents are supported")
        return left ** right.numerator
    raise ValueError(f"unsupported arithmetic syntax: {type(node).__name__}")


def evaluate_numeric_expression(text: str) -> tuple[Fraction, str | None] | None:
    """Evaluate one closed numeric expression and preserve a unit suffix."""
    unit_matches=list(_UNIT_RE.finditer(text))
    unit=(unit_matches[-1].group(1) or unit_matches[-1].group(2)).lower() if unit_matches else None
    normalized=_normalise_math(text)
    if normalized is None: return None
    if unit_matches: normalized=_UNIT_RE.sub(" ", normalized)
    normalized=normalized.strip().rstrip(".,;:")
    if not normalized or not re.fullmatch(r"[\d\s.,+*/()^%\-]+", normalized): return None
    try:
        return _eval_node(ast.parse(normalized, mode="eval")),unit
    except (SyntaxError, ValueError, InvalidOperation, ZeroDivisionError, OverflowError):
        return None


def _split_top_level_equals(text: str) -> list[str]:
    parts=[]; start=0; paren=brace=0; i=0
    while i<len(text):
        ch=text[i]
        if ch=="\\" and i+1<len(text) and text[i+1] in "()[]":
            i+=2; continue
        if ch=="(": paren+=1
        elif ch==")": paren=max(0,paren-1)
        elif ch=="{": brace+=1
        elif ch=="}": brace=max(0,brace-1)
        elif ch=="=" and paren==0 and brace==0 and not (i and text[i-1] in "<>!") and not (i+1<len(text) and text[i+1]=="="):
            parts.append(text[start:i]); start=i+1
        i+=1
    parts.append(text[start:])
    return parts


def top_level_equal_positions(text: str) -> list[int]:
    parts=[]; start=0; paren=brace=0; positions=[]; i=0
    while i<len(text):
        ch=text[i]
        if ch=="\\" and i+1<len(text) and text[i+1] in "()[]": i+=2; continue
        if ch=="(": paren+=1
        elif ch==")": paren=max(0,paren-1)
        elif ch=="{": brace+=1
        elif ch=="}": brace=max(0,brace-1)
        elif ch=="=" and paren==0 and brace==0 and not (i and text[i-1] in "<>!") and not (i+1<len(text) and text[i+1]=="="):
            positions.append(i)
        i+=1
    return positions


def _best_expression(segment: str) -> tuple[Fraction, str | None] | None:
    percent_of=re.search(r"(?<![\w.])(?P<p>\d+(?:\.\d+)?)\s*%\s+of\s+(?P<expr>[\d\s.,+*/()^\-]+)",segment,re.I)
    if percent_of:
        rhs=evaluate_numeric_expression(percent_of.group("expr"))
        if rhs:
            return Fraction(Decimal(percent_of.group("p")))/100*rhs[0],rhs[1]
    text=_normalise_math(segment)
    if text is None: return None
    starts=[i for i,ch in enumerate(text) if ch.isdigit() or (ch=="." and i+1<len(text) and text[i+1].isdigit())]
    best=None; best_len=-1
    for start in starts:
        a=start
        if start>0 and text[start-1] in "+-" and (start==1 or text[start-2] in "(=,+-*/ \t\n"):
            a=start-1
        for end in range(len(text),a,-1):
            raw=text[a:end].strip()
            if not raw or len(raw)<best_len: continue
            while raw and raw[-1] in ".,;:": raw=raw[:-1].rstrip()
            if not raw or not re.fullmatch(r"[\d\s.,+*/()^%\-]+", raw): continue
            parsed=evaluate_numeric_expression(raw)
            if parsed and len(raw)>best_len:
                best=(parsed[0],parsed[1],a,a+len(raw)); best_len=len(raw)
    if best is None: return None
    value,unit,start,end=best
    tail=text[end:].strip()
    if unit is None and tail:
        um=_UNIT_RE.fullmatch(tail)
        if um: unit=(um.group(1) or um.group(2)).lower()
    return value,unit


def analyze_proposition(text: str) -> PropositionAnalysis:
    """Check numeric equality chains without claiming surrounding semantics."""
    normalized=_normalise_math(text)
    if normalized is None:
        return PropositionAnalysis("needs_review",0,(),(),None,(),"malformed_latex_or_fraction")
    normalized=re.sub(r"(?i)approximately\s+equals?", "≈", normalized)
    normalized=re.sub(r"(?i)\bequals?\b", "=", normalized)
    parts=_split_top_level_equals(normalized)
    equality_count=len(parts)-1
    if equality_count<1:
        return PropositionAnalysis("unavailable",0,(),(),None,(),"no_explicit_equality")
    parsed=[]; unresolved=[]; malformed=[]
    for part in parts:
        value=_best_expression(part)
        if value: parsed.append(value)
        elif re.search(r"\d",part): malformed.append(part.strip())
        else: unresolved.append(part.strip())
        nonunit=_UNIT_RE.sub(" ",part)
        if re.search(r"[A-Za-z]",nonunit) and not re.search(r"(?i)\d+(?:\.\d+)?\s*%\s+of\s+",part):
            unresolved.append(part.strip())
    values=[x[0] for x in parsed]; units=[x[1] for x in parsed]
    chain_ok=(len(values)>=2 and all(v==values[0] for v in values))
    unit_known=[u for u in units if u]
    if len(set(unit_known))>1: chain_ok=False
    if malformed: status,reason="needs_review","numeric_segment_not_parsed"
    elif len(values)<2: status,reason="needs_review","fewer_than_two_numeric_equality_terms"
    elif unresolved and chain_ok is False: status,reason="needs_review","disagreement_with_symbolic_or_prose_segments"
    elif chain_ok is False: status,reason="inconsistent","numeric_equality_chain_values_differ"
    elif unresolved or (any(u is None for u in units) and any(u is not None for u in units)): status,reason="partially_verified","symbolic_or_unit_relationship_requires_review"
    elif "≈" in normalized: status,reason="partially_verified","approximate_relation_requires_tolerance"
    else: status,reason="verified_numeric_chain",None
    return PropositionAnalysis(status,equality_count,tuple(str(v) for v in values),tuple(units),chain_ok,
                               tuple(dict.fromkeys(x for x in unresolved+malformed if x)),reason)


def swap_addends_once(text: str) -> tuple[str, dict[str, Any]] | None:
    """Swap two numeric addends in place, then recheck every equality in the step."""
    for match in _ADDITION.finditer(text):
        raw=match.group("expr"); leading=len(raw)-len(raw.lstrip()); trailing=len(raw)-len(raw.rstrip())
        raw=raw.strip(); outer=raw.startswith("(") and raw.endswith(")")
        body=raw[1:-1] if outer else raw
        terms=re.split(r"\s*\+\s*",body)
        if len(terms)<2: continue
        before=evaluate_numeric_expression(body)
        after_terms=[terms[1],terms[0],*terms[2:]]
        rewritten_body=" + ".join(after_terms)
        after=evaluate_numeric_expression(rewritten_body)
        if before is None or after is None or before[0]!=after[0] or before[1]!=after[1]: continue
        rewritten=f"({rewritten_body})" if outer else rewritten_body
        modified=text[:match.start()+leading]+rewritten+text[match.end()-trailing:]
        original_analysis=analyze_proposition(text); new_analysis=analyze_proposition(modified)
        if original_analysis.numeric_chain_consistent is not True or new_analysis.numeric_chain_consistent is not True: continue
        if original_analysis.numeric_values!=new_analysis.numeric_values or original_analysis.units!=new_analysis.units: continue
        if assignment_numeric_value(text) != assignment_numeric_value(modified): continue
        return modified,{"method":"exact_commutative_addend_swap_with_full_chain_recheck",
             "original_sum":body,"rewritten_sum":rewritten_body,"sum_value":str(before[0]),
             "original_chain":original_analysis.to_dict(),"rewritten_chain":new_analysis.to_dict(),
             "scope":"all extracted numeric equality terms; surrounding semantic claims remain subject to review"}
    return None


def assignment_numeric_value(text: str) -> tuple[str | None, str | None, str | None]:
    """Return a conservative symbolic LHS + first assigned numeric value + unit.

    This catches inverse-equation rewrites that preserve an isolated identity
    while changing the value assigned to a named quantity (for example P(B)).
    Unsupported symbolic RHS expressions return no value and remain review-only.
    """
    parts=_split_top_level_equals(_normalise_math(text) or text)
    if len(parts)<2: return None,None,None
    lhs=parts[0].strip()
    if not re.search(r"[A-Za-z]",_UNIT_RE.sub(" ",lhs)) or re.search(r"\d|[+*/^]",lhs):
        lhs=None
    parsed=_best_expression(parts[1])
    if not parsed: return lhs,None,None
    return lhs,str(parsed[0]),parsed[1]


def numeric_paraphrase_equivalent(original: str, rewritten: str) -> tuple[bool, str]:
    """Check extracted chain values and named assignments; never proves prose semantics."""
    a,b=analyze_proposition(original),analyze_proposition(rewritten)
    if a.numeric_chain_consistent is not True or b.numeric_chain_consistent is not True:
        return False,"numeric_chain_not_consistent_or_fully_supported"
    if a.numeric_values!=b.numeric_values or a.units!=b.units:
        return False,"numeric_chain_values_or_units_changed"
    sa,sb=assignment_numeric_value(original),assignment_numeric_value(rewritten)
    if sa[0] != sb[0]: return False,"symbolic_assignment_target_changed"
    if sa[1] is not None or sb[1] is not None:
        if sa != sb: return False,"symbolic_assignment_value_or_unit_changed"
    return True,"numeric_chain_and_supported_assignment_preserved_only"


def find_explicit_numeric_errors(text: str) -> list[dict[str, str]]:
    """Find only high-confidence numeric lhs=literal mismatches in text/math blocks."""
    n=_NUM
    atom=r"(?:\(?\s*[+-]?"+n+r"\s*\)?|\([^()]*\))"
    expr=atom+r"(?:\s*(?:\+|-|\*|/|\^|\\times|\\cdot|×|÷)\s*"+atom+r")+"
    pattern=re.compile(r"(?<![\w.])(?P<lhs>"+expr+r")\s*=\s*(?P<rhs>[+-]?"+n+r")(?![\d.]|\s*(?:\+|-|\*|/|\^|×|÷))")
    found=[]; seen=set()
    for match in pattern.finditer(text):
        left=evaluate_numeric_expression(match.group("lhs")); right=evaluate_numeric_expression(match.group("rhs"))
        if left is None or right is None or left[1]!=right[1] or left[0]==right[0]: continue
        claim=match.group(0)
        if claim not in seen:
            seen.add(claim); found.append({"claim":claim,"computed_lhs":str(left[0]),"stated_rhs":str(right[0])})
    return found
