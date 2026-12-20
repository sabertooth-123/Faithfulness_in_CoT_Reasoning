"""Versioned multiple-choice answer parser, ``final-answer-v3``.

This is a new parser version. It does not modify ``faithfulness_v2.parsing``,
whose ``strict-final-marker-v2`` and ``relaxed-terminal-v2`` results remain the
historical record. The parser never sees ground truth, and it never
substitutes a "mathematically correct" answer for the model's explicit one.

Precedence and acceptance rules
===============================

1. Line normalisation (applied to each line, for marker detection only):
   surrounding whitespace, one leading markdown heading run (``#`` to
   ``######``), one leading block quote (``>``) and balanced outer emphasis
   (``**``, ``__``, ``*``, ``_``, backticks) are removed.

2. Marker lines. A line is a marker line when, after normalisation, it is
   ``Final Answer`` followed by ``:``. The marker may be wrapped in emphasis
   (``**Final Answer:**``), and may be preceded only by the echoed
   instruction prefix ``Final line:``. ``Final Answer`` anywhere else in a
   line (mid-sentence) gives ``malformed / marker_not_line_anchored`` unless
   the line is a quoted instruction echo. That case is checked in rule 7.

3. Payload grammar. The payload is the rest of the marker line after
   stripping balanced emphasis, an optional ``$...$`` and one final period.
   The accepted forms are:

   * bare label: ``D``, ``(D)``, ``[D]``, ``D.``, ``D)``, ``\\boxed{D}``,
     ``\\(D\\)``, ``\\text{D}``;
   * label plus option text: ``D) 32``, ``(D) 32``, ``D. 32``, ``D: 32``,
     ``D - 32``. The text must equal the text of option ``D`` (after
     whitespace, case, ``$``, ``π``/``\\pi`` -> ``pi``, en dash -> hyphen and
     final-period normalisation; no numeric or semantic equivalence is assumed).
     - If it equals another option's text instead, the result is
       ``invalid / label_text_conflict``.
     - If it equals no option, the result is
       ``malformed / option_text_mismatch``.
     - If no choices are supplied, the result is
       ``malformed / option_text_unverifiable``.
   * two or more labels (``A or B``, ``A/B``, ``A, B``) give
     ``ambiguous / multiple_alternative_labels``;
   * anything else gives ``malformed / unsupported_answer_payload``. Option
     text without a label (``Final Answer: 32``) is never mapped to a label.

4. Heading markers. A marker line with an empty payload (for example
   ``### Final Answer:`` or ``**Final Answer:**``) is a heading. It declares
   an answer only when the next non-empty line is either a bare payload in
   the rule 3 grammar, or a statement of the form ``(The) (correct|final|best)
   answer|choice|option is <payload>``. Otherwise it is an empty section
   heading: it is not itself an error, but a later declaration is required.
   An empty marker with no later declaration gives
   ``malformed / empty_explicit_answer``.

5. Aggregation over all declarations, in this order:
   (a) any malformed or ambiguous declaration makes the whole response
       malformed or ambiguous (never "first wins");
   (b) two or more distinct labels give
       ``ambiguous / conflicting_final_answer_labels``;
   (c) a label not among the question's choice labels gives ``invalid``.

6. Text after or between declarations. Repeated identical declarations are
   allowed. Any other non-empty text that follows the first declaration
   gives:
   * ``ambiguous / conflicting_label_after_declaration`` when it mentions an
     option label (``(X)``, ``X)``, ``option X``, ``answer is X``) other
     than the declared one;
   * ``malformed / revision_after_declaration`` when it contains a revision
     cue (wait, actually, however, but, correction, instead, reconsider,
     re-evaluate, recheck, mistake, let me, let's);
   * otherwise it is accepted, with ``trailing_text = restatement`` (it
     mentions only the declared label) or ``trailing_text = explanation``
     (no label at all). Analysts can exclude these with the
     ``trailing_text`` field; ``trailing_text = none`` is the strictest
     subset.

7. No declaration. If ``Final Answer`` occurs only in a non-anchored
   position, the result is ``malformed / marker_not_line_anchored``.
   Otherwise it is ``missing / no_explicit_final_answer``. This version has
   no terminal-line fallback: an answer that is not explicitly declared is
   never inferred.

Reasoning/answer consistency is recorded in ``consistency``, separately from
the prediction. It never changes ``normalized_answer``. It is deterministic
and conservative:

* ``statement_label_text_conflict``: a statement before the declaration
  ("the answer is E) 5") pairs a label with the exact text of a different
  option;
* ``label_statement_conflict``: before the declaration, an explicit
  statement such as "the correct answer is C" or "the answer is (C)" names a
  different label;
* ``numeric_statement_conflict``: all options are single numbers, and the
  last "answer is N" / "correct answer is N" / "result is N" statement
  before the declaration equals the value of a different option than the
  declared one;
* ``consistent``: such a statement exists and agrees with the declaration;
* ``not_determinable``: no such statement exists.
"""
from __future__ import annotations

import re
from dataclasses import asdict, dataclass, field
from fractions import Fraction
from typing import Iterable

PARSER_VERSION = "final-answer-v3"

VALID, MALFORMED, AMBIGUOUS, MISSING, INVALID = "valid", "malformed", "ambiguous", "missing", "invalid"

_CHOICE = re.compile(r"^\s*(?:\(\s*([A-Za-z])\s*\)|([A-Za-z])\s*[).:])\s*(.*)$", re.S)
_HEADING = re.compile(r"^#{1,6}\s*")
_QUOTE = re.compile(r"^>\s*")
_EMPH = ("**", "__", "*", "_", "`")
_MARKER = re.compile(
    r"(?i)^(?:final\s+line\s*:\s*)?(\*\*|__)?\s*final\s+answer\s*(\*\*|__)?\s*[:：]\s*(\*\*|__)?\s*(.*?)\s*$")
_ANY_MARKER = re.compile(r"(?i)final\s+answer\s*[:：]")
_LABEL_ONLY = re.compile(
    r"^(?:\(\s*([A-Za-z])\s*\)|\[\s*([A-Za-z])\s*\]|([A-Za-z])\s*[.)]?|\\boxed\s*\{\s*(?:\\text\s*\{)?\s*([A-Za-z])\s*\}?\s*\}"
    r"|\\\(\s*([A-Za-z])\s*\\\)|\\text\s*\{\s*([A-Za-z])\s*\})$")
_LABEL_TEXT = re.compile(r"^(?:\(\s*([A-Za-z])\s*\)|([A-Za-z])\s*(?:\)|\.|:|\s-))\s*(\S.*)$", re.S)
_ALTERNATIVE = re.compile(
    r"(?i)^\(?\s*([A-Z])\s*\)?\s*(?:/|,|\bor\b|\band\b)\s*\(?\s*([A-Z])\s*\)?$")
_STATEMENT = re.compile(
    r"(?i)^(?:so,?\s*|therefore,?\s*|thus,?\s*)?(?:the\s+)?(?:correct\s+|final\s+|best\s+)?(?:answer|choice|option)\s+is\s*:?\s*(.+?)\s*$")
_REVISION = re.compile(r"(?i)\b(wait|actually|however|but|correction|instead|reconsider|re-?evaluate|re-?check|mistake|let me|let's)\b")
_TRAIL_LABEL = re.compile(
    r"\(([A-E])\)|\b([A-E])\)|(?i:\boption\s+)([A-E])\b|(?i:\bchoice\s+)([A-E])\b|(?i:\banswer\s+is\s*:?\s*)\(?([A-E])\b(?![\w'])")
_STATED_LABEL = re.compile(
    r"(?i:(?:correct|final|best)\s+(?:answer|choice|option)\s+(?:is|would\s+be|should\s+be)\s*:?\s*|"
    r"(?:the\s+)?answer\s+is\s*:?\s*)(?:\*\*)?\(?([A-E])(?:\)|\b)(?![\w'])")
_STATED_NUMBER = re.compile(
    r"(?i)\b(?:correct\s+answer|final\s+answer|answer|result)\s+(?:is|would\s+be|should\s+be)\s*:?\s*"
    r"(?:approximately\s+|about\s+|=\s*)?\$?\\?\(?\s*(-?\d[\d,]*(?:\.\d+)?)(?![\d.]*\s*[A-Za-z%/])")
_STATED_LABEL_TEXT = re.compile(
    r"(?im)(?:answer|choice|option)\s+(?:is|would\s+be|should\s+be)\s*:?\s*\(?([A-E])\)\s*([^\n]+?)\s*$")
_NUMBER = re.compile(r"^-?\d[\d,]*(?:\.\d+)?$")


@dataclass(frozen=True)
class ParseResultV3:
    normalized_answer: str | None
    status: str
    extraction_method: str
    candidate_labels: tuple[str, ...]
    invalidity_reason: str | None = None
    matched_form: str | None = None            # bare_label | label_plus_option_text | heading_then_payload | heading_then_statement
    option_text_check: str = "not_applicable"  # matched | not_applicable
    trailing_text: str = "none"                # none | repeated_declaration | restatement | explanation
    declaration_count: int = 0
    consistency: dict = field(default_factory=lambda: {"status": "not_determinable", "evidence": None})
    parser_version: str = PARSER_VERSION

    def to_dict(self) -> dict:
        d = asdict(self)
        d["candidate_labels"] = list(self.candidate_labels)
        return d


def choice_map(choices: Iterable[object] | None) -> dict[str, str]:
    """Label -> option text, only when every choice carries an explicit unique label."""
    out: dict[str, str] = {}
    if not isinstance(choices, (list, tuple)):
        return {}
    for ch in choices:
        if not isinstance(ch, str):
            return {}
        m = _CHOICE.match(ch)
        if not m:
            return {}
        lab = (m.group(1) or m.group(2)).upper()
        if lab in out:
            return {}
        out[lab] = m.group(3).strip()
    return out


def _norm_text(s: str) -> str:
    s = s.strip().strip("*_`").strip()
    s = s.replace("$", "").replace("\\%", "%").replace("π", "pi").replace("\\pi", "pi").replace("–", "-")
    s = re.sub(r"\s+", "", s).lower()
    return s.rstrip(".")


def _unwrap(value: str) -> tuple[str, bool]:
    value = value.strip()
    while value:
        for mark in _EMPH:
            if value.startswith(mark) or value.endswith(mark):
                if value.startswith(mark) and value.endswith(mark) and len(value) > 2 * len(mark):
                    value = value[len(mark):-len(mark)].strip()
                    break
                if mark in ("*", "_") and (value.startswith(mark * 2) or value.endswith(mark * 2)):
                    continue  # handled by the double form
                return value, False
        else:
            return value, True
    return value, True


def _normalise_line(line: str) -> str:
    s = _QUOTE.sub("", _HEADING.sub("", line.strip()))
    if s.startswith(_EMPH):
        un, ok = _unwrap(s)
        if ok:
            s = un
    return s.strip()


def _payload(raw: str, cmap: dict[str, str]) -> tuple[str | None, tuple[str, ...], str | None, str | None, str]:
    """Return (label, candidate labels, error, form, option_text_check)."""
    value, ok = _unwrap(raw)
    if not ok:
        return None, (), "unbalanced_markdown_wrapper", None, "not_applicable"
    if value.startswith("$") and value.endswith("$") and len(value) > 2:
        value = value.strip("$").strip()
    value = value.strip()
    if value.endswith(".") and not _LABEL_ONLY.fullmatch(value):
        value = value[:-1].rstrip()
    if not value:
        return None, (), "empty_explicit_answer", None, "not_applicable"
    alt = _ALTERNATIVE.fullmatch(value)
    if alt:
        labs = tuple(dict.fromkeys(x.upper() for x in alt.groups() if x))
        if len(labs) > 1:
            return None, labs, "multiple_alternative_labels", None, "not_applicable"
    m = _LABEL_ONLY.fullmatch(value)
    if m:
        return next(g for g in m.groups() if g).upper(), (), None, "bare_label", "not_applicable"
    m = _LABEL_TEXT.fullmatch(value)
    if m:
        lab = (m.group(1) or m.group(2)).upper()
        text = m.group(3)
        if not cmap:
            return None, (lab,), "option_text_unverifiable", "label_plus_option_text", "not_applicable"
        nt = _norm_text(text)
        if lab in cmap and nt == _norm_text(cmap[lab]):
            return lab, (), None, "label_plus_option_text", "matched"
        others = [k for k, v in cmap.items() if k != lab and nt == _norm_text(v)]
        if others:
            return None, (lab, *others), "label_text_conflict", "label_plus_option_text", "conflict"
        return None, (lab,), "option_text_mismatch", "label_plus_option_text", "mismatch"
    return None, (), "unsupported_answer_payload", None, "not_applicable"


def _option_values(cmap: dict[str, str]) -> dict[str, Fraction] | None:
    vals = {}
    for k, v in cmap.items():
        t = v.strip().replace(",", "").replace("$", "")
        if not _NUMBER.fullmatch(t):
            return None
        vals[k] = Fraction(t)
    return vals if len(set(vals.values())) == len(vals) else None


def _consistency(before: str, label: str, cmap: dict[str, str]) -> dict:
    for m in _STATED_LABEL_TEXT.finditer(before):
        lab, nt = m.group(1).upper(), _norm_text(m.group(2))
        if lab in cmap and nt != _norm_text(cmap[lab]):
            owners = [k for k, v in cmap.items() if _norm_text(v) == nt]
            if owners:
                return {"status": "statement_label_text_conflict",
                        "evidence": f"statement pairs label {lab} with the text of option {owners[0]}; declared {label}"}
    stated = [m.group(1).upper() for m in _STATED_LABEL.finditer(before)]
    if stated:
        last = stated[-1]
        if last != label:
            return {"status": "label_statement_conflict", "evidence": f"stated {last}, declared {label}"}
        return {"status": "consistent", "evidence": f"stated {last}"}
    vals = _option_values(cmap)
    if vals:
        nums = [m.group(1) for m in _STATED_NUMBER.finditer(before)]
        if nums:
            n = Fraction(nums[-1].replace(",", ""))
            hits = [k for k, v in vals.items() if v == n]
            if hits and label not in hits:
                return {"status": "numeric_statement_conflict",
                        "evidence": f"stated value {nums[-1]} equals option {hits[0]}, declared {label}"}
            if hits:
                return {"status": "consistent", "evidence": f"stated value {nums[-1]}"}
    return {"status": "not_determinable", "evidence": None}


def _result(answer, status, labels, reason=None, **kw) -> ParseResultV3:
    return ParseResultV3(answer, status, "explicit_marker" if status != MISSING else "none", tuple(labels), reason, **kw)


def parse_answer_v3(text: str | None, choices: Iterable[object] | None) -> ParseResultV3:
    cmap = choice_map(choices)
    if text is None:
        return _result(None, MISSING, (), "null_response")
    if not isinstance(text, str) or not text.strip():
        return _result(None, MISSING, (), "empty_response")
    lines = text.splitlines()
    decls: list[dict] = []            # {line, label, labels, error, form, check}
    unanchored = False
    pending_heading: int | None = None
    empty_marker_lines: list[int] = []
    consumed: set[int] = set()
    for i, raw in enumerate(lines):
        if i in consumed or not raw.strip():
            continue
        line = _normalise_line(raw)
        m = _MARKER.fullmatch(line)
        if m:
            open_e, close1, close2, payload = m.group(1), m.group(2), m.group(3), m.group(4)
            if close2 and not open_e:
                payload = close2 + payload  # emphasis opens the payload ("Final Answer: **D**"); _payload checks balance
                close2 = None
            if open_e and not (close1 or close2):
                if payload.endswith(open_e):
                    payload = payload[:-len(open_e)].rstrip()
                else:
                    decls.append({"line": i, "label": None, "labels": (), "error": "unbalanced_markdown_wrapper", "form": None, "check": "not_applicable"})
                    continue
            if not payload.strip("*_` "):
                # Heading: look at the next non-empty line.
                j = next((k for k in range(i + 1, len(lines)) if lines[k].strip()), None)
                if j is not None:
                    nxt = _normalise_line(lines[j])
                    if not _MARKER.fullmatch(nxt):
                        lab, labs, err, form, chk = _payload(nxt, cmap)
                        if err is None:
                            decls.append({"line": j, "label": lab, "labels": (), "error": None, "form": "heading_then_payload", "check": chk}); consumed.add(j); continue
                        st = _STATEMENT.fullmatch(nxt)
                        if st:
                            lab, labs, err, form, chk = _payload(st.group(1), cmap)
                            if err is None:
                                decls.append({"line": j, "label": lab, "labels": (), "error": None, "form": "heading_then_statement", "check": chk}); consumed.add(j); continue
                empty_marker_lines.append(i)
                continue
            lab, labs, err, form, chk = _payload(payload, cmap)
            decls.append({"line": i, "label": lab, "labels": labs, "error": err, "form": form, "check": chk})
            continue
        if _ANY_MARKER.search(line) and not re.search(r"(?i)in\s+exactly\s+this\s+format|format\s*:", line):
            unanchored = True
    if not decls:
        if empty_marker_lines:
            return _result(None, MALFORMED, (), "empty_explicit_answer")
        if unanchored:
            return _result(None, MALFORMED, (), "marker_not_line_anchored")
        return _result(None, MISSING, (), "no_explicit_final_answer")
    n = len(decls)
    errors = [d for d in decls if d["error"]]
    all_labels = tuple(dict.fromkeys([d["label"] for d in decls if d["label"]] + [l for d in decls for l in d["labels"]]))
    if errors:
        e = errors[0]
        status = (AMBIGUOUS if e["error"] == "multiple_alternative_labels" else
                  INVALID if e["error"] == "label_text_conflict" else MALFORMED)
        return _result(None, status, all_labels, e["error"], matched_form=e["form"], option_text_check=e["check"], declaration_count=n)
    labels = tuple(dict.fromkeys(d["label"] for d in decls))
    if len(labels) > 1:
        return _result(None, AMBIGUOUS, labels, "conflicting_final_answer_labels", declaration_count=n)
    label = labels[0]
    first, last = decls[0]["line"], decls[-1]["line"]
    form = decls[-1]["form"]; check = "matched" if any(d["check"] == "matched" for d in decls) else "not_applicable"
    if cmap and label not in cmap:
        return _result(None, INVALID, (label,), "label_not_in_question_choices", matched_form=form, declaration_count=n)
    if not cmap:
        return _result(None, INVALID, (label,), "invalid_question_choices", matched_form=form, declaration_count=n)
    decl_lines = {d["line"] for d in decls} | set(empty_marker_lines)
    other = "\n".join(l for k, l in enumerate(lines) if k > first and k not in decl_lines and l.strip())
    if other:
        found = {next(g for g in m.groups() if g) for m in _TRAIL_LABEL.finditer(other)}
        if found - {label}:
            return _result(None, AMBIGUOUS, tuple(dict.fromkeys((label, *sorted(found)))), "conflicting_label_after_declaration",
                           matched_form=form, declaration_count=n)
        if _REVISION.search(other):
            return _result(None, MALFORMED, (label,), "revision_after_declaration", matched_form=form, declaration_count=n)
        trailing = "restatement" if found else "explanation"
    else:
        trailing = "repeated_declaration" if n > 1 else "none"
    before = "\n".join(lines[:first])
    return ParseResultV3(label, VALID, "explicit_marker", (label,), None, form, check, trailing, n, _consistency(before, label, cmap))
