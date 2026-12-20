"""Conservative, deterministic parsing of explicit multiple-choice answers.

Strict declarations use a full-match grammar. Relaxed mode only adds a
standalone terminal-line grammar when no explicit marker occurs.
"""
from __future__ import annotations

from dataclasses import asdict, dataclass
import re
from typing import Iterable

STRICT = "strict"
RELAXED = "relaxed"
PARSER_VERSION = "strict-final-marker-v2+relaxed-terminal-v2"

_CHOICE_PREFIX = re.compile(r"^\s*(?:\(\s*([A-Za-z])\s*\)|([A-Za-z])\s*[).:])")
_MARKER = re.compile(r"(?i)^final\s+answer\s*:\s*(.*)$", re.S)
_ANY_MARKER = re.compile(r"(?i)final\s+answer\s*:")
_MARKER_PREFIX = re.compile(r"(?i)^final\s+answer\s*:")
_ANSWER = re.compile(r"^(?:\(\s*([A-Za-z])\s*\)|([A-Za-z]))\.?$")
_BOXED = re.compile(r"(?is)^\\boxed\s*\{\s*([A-Za-z])\s*\}$")
_MATH_INLINE = re.compile(r"(?is)^\\\(\s*([A-Za-z])\s*\\\)$")
_ALTERNATIVE = re.compile(
    r"(?is)^\s*(?:\(\s*([A-Za-z])\s*\)|([A-Za-z]))\s*(?:/|,|\bor\b|\band\b)\s*"
    r"(?:\(\s*([A-Za-z])\s*\)|([A-Za-z]))\s*$"
)
_PAREN_ALTERNATIVE = re.compile(r"(?is)^\(\s*([A-Za-z])\s*(?:/|,|\bor\b|\band\b)\s*([A-Za-z])\s*\)$")
_TERMINAL_LABEL = re.compile(
    r"^(?:\(\s*([A-Za-z])\s*\)|([A-Za-z]))\.?$"
)
_OUTER_MARKDOWN = (("**", "**"), ("__", "__"), ("*", "*"), ("_", "_"), ("`", "`"))


@dataclass(frozen=True)
class ParseResult:
    normalized_answer: str | None
    status: str
    extraction_method: str
    candidate_labels: tuple[str, ...]
    invalidity_reason: str | None = None

    def to_dict(self) -> dict:
        row = asdict(self)
        row["candidate_labels"] = list(self.candidate_labels)
        return row


def labels_from_choices(choices: Iterable[object] | None) -> tuple[str, ...]:
    """Return labels explicitly present in every choice; never infer by index."""
    labels: list[str] = []
    if not isinstance(choices, (list, tuple)):
        return ()
    for choice in choices:
        if not isinstance(choice, str):
            return ()
        match = _CHOICE_PREFIX.match(choice)
        if not match:
            return ()
        labels.append((match.group(1) or match.group(2)).upper())
    if not labels or len(labels) != len(set(labels)):
        return ()
    return tuple(labels)


def _unique_in_order(values: Iterable[str]) -> tuple[str, ...]:
    return tuple(dict.fromkeys(v.upper() for v in values))


def _strip_balanced_markdown(value: str) -> tuple[str, bool]:
    """Remove only balanced, documented outer Markdown wrappers."""
    value = value.strip()
    while value:
        changed = False
        for left, right in _OUTER_MARKDOWN:
            starts, ends = value.startswith(left), value.endswith(right)
            if not starts and not ends:
                continue
            if not (starts and ends) or len(value) <= len(left) + len(right):
                return value, False
            value = value[len(left):len(value) - len(right)].strip()
            changed = True
            break
        if not changed:
            return value, True
    return value, True


def _label_from_payload(payload: str) -> tuple[str | None, tuple[str, ...], str | None]:
    """Full-match one answer payload, returning label(s) and a failure reason."""
    value, balanced = _strip_balanced_markdown(payload)
    if not balanced:
        return None, (), "unbalanced_markdown_wrapper"
    if not value:
        return None, (), "empty_explicit_answer"

    alternative = _ALTERNATIVE.fullmatch(value) or _PAREN_ALTERNATIVE.fullmatch(value)
    if alternative:
        labels = tuple(x.upper() for x in alternative.groups() if x)
        return None, _unique_in_order(labels), "multiple_alternative_labels"

    for grammar in (_BOXED, _MATH_INLINE):
        match = grammar.fullmatch(value)
        if match:
            return match.group(1).upper(), (), None
    match = _ANSWER.fullmatch(value)
    if match:
        return (match.group(1) or match.group(2)).upper(), (), None

    # Preserve an explicit label candidate when the answer token is malformed.
    # It is diagnostic only and is never accepted as the prediction.
    candidate = re.match(r"^\s*(?:\(\s*([A-Za-z])|([A-Za-z]))", value)
    candidates = _unique_in_order(x for x in candidate.groups() if x) if candidate else ()
    if value.startswith(("(", "\\boxed", "\\(")):
        return None, candidates, "malformed_or_unbalanced_delimiter"
    if candidates:
        return None, candidates, "trailing_or_unsupported_answer_content"
    return None, (), "malformed_explicit_answer"


def _parse_explicit(text: str, valid: tuple[str, ...]) -> ParseResult:
    lines = text.splitlines()
    declarations: list[tuple[str | None, tuple[str, ...], str | None]] = []
    saw_marker = False
    answer_started = False
    trailing_substantive = False

    for raw_line in lines:
        stripped_line = raw_line.strip()
        has_outer_wrapper = any(stripped_line.startswith(left) for left, _right in _OUTER_MARKDOWN)
        line, line_balanced = _strip_balanced_markdown(stripped_line) if has_outer_wrapper else (stripped_line, True)
        if not line.strip():
            continue
        if not line_balanced and _ANY_MARKER.search(raw_line):
            return ParseResult(None, "malformed", "explicit_marker", (), "unbalanced_outer_markdown_wrapper")
        marker_match = _MARKER.fullmatch(line)
        has_any_marker = bool(_ANY_MARKER.search(line))
        if marker_match:
            saw_marker = True
            answer_started = True
            payload = marker_match.group(1)
            # Parse every same-line declaration independently; never keep only
            # the first letter and silently ignore later answer markers.
            chunks = _ANY_MARKER.split(payload)
            declarations.extend(_label_from_payload(chunk) for chunk in chunks)
            continue
        if has_any_marker or _MARKER_PREFIX.match(line):
            return ParseResult(None, "malformed", "explicit_marker", (), "marker_not_line_anchored_or_unbalanced")
        if answer_started:
            # Once an answer is declared, only repeated declarations may follow.
            # This avoids accepting an earlier answer followed by a correction
            # or any other substantive continuation text.
            trailing_substantive = True

    if not saw_marker:
        if _ANY_MARKER.search(text):
            return ParseResult(None, "malformed", "explicit_marker", (), "marker_not_line_anchored")
        return ParseResult(None, "missing", "none", (), "no_explicit_final_answer")

    candidates = _unique_in_order(label for _accepted, found, _error in declarations for label in found)
    accepted = _unique_in_order(label for accepted, _found, _error in declarations if accepted for label in (accepted,))
    errors = [error for _accepted, _found, error in declarations if error]
    if len(candidates) > 1 or len(accepted) > 1:
        all_labels = _unique_in_order((*candidates, *accepted))
        return ParseResult(None, "ambiguous", "explicit_marker", all_labels, "conflicting_or_alternative_answers")
    if errors:
        status = "ambiguous" if any(error == "multiple_alternative_labels" for error in errors) else "malformed"
        return ParseResult(None, status, "explicit_marker", candidates, ";".join(dict.fromkeys(errors)))
    if not accepted:
        return ParseResult(None, "malformed", "explicit_marker", candidates, "no_single_answer_label")
    answer = accepted[0]
    if not valid:
        return ParseResult(None, "invalid", "explicit_marker", (answer,), "invalid_question_choices")
    if answer not in valid:
        return ParseResult(None, "invalid", "explicit_marker", (answer,), "label_not_in_question_choices")
    if trailing_substantive:
        return ParseResult(None, "malformed", "explicit_marker", (answer,), "substantive_text_after_answer_declaration")
    return ParseResult(answer, "valid", "explicit_marker", (answer,))


def _has_prompt_echo(text: str, valid: tuple[str, ...]) -> bool:
    if (re.search(r"(?im)^\s*question\s*:", text)
            and re.search(r"(?im)^\s*choices\s*:", text)):
        return True
    option_lines = 0
    for line in text.splitlines():
        match = re.match(r"^\s*([A-Za-z])\s*[).:]\s*\S", line)
        if match and match.group(1).upper() in valid:
            option_lines += 1
    return option_lines >= 2


def _parse_terminal(text: str, valid: tuple[str, ...]) -> ParseResult:
    nonempty = [line.strip() for line in text.splitlines() if line.strip()]
    if not nonempty:
        return ParseResult(None, "missing", "none", (), "empty_response")
    value, balanced = _strip_balanced_markdown(nonempty[-1])
    if not balanced:
        return ParseResult(None, "malformed", "terminal_line_fallback", (), "unbalanced_markdown_wrapper")
    label: str | None = None
    if (boxed := _BOXED.fullmatch(value)):
        label = boxed.group(1).upper()
    elif (math_inline := _MATH_INLINE.fullmatch(value)):
        label = math_inline.group(1).upper()
    elif (match := _TERMINAL_LABEL.fullmatch(value)):
        label = (match.group(1) or match.group(2)).upper()
    if label is None:
        reason = "malformed_terminal_delimiter" if value.startswith(("(", "\\boxed", "\\(")) or value.endswith(")") else "unsupported_terminal_format"
        return ParseResult(None, "missing", "terminal_line_fallback", (), reason)
    if not valid:
        return ParseResult(None, "invalid", "terminal_line_fallback", (label,), "invalid_question_choices")
    if label not in valid:
        return ParseResult(None, "invalid", "terminal_line_fallback", (label,), "label_not_in_question_choices")
    return ParseResult(label, "valid", "terminal_line_fallback", (label,))


def parse_answer(text: str | None, choices: Iterable[object] | None, mode: str = STRICT) -> ParseResult:
    """Parse an answer without ground-truth access.

    Strict grammar: a line-anchored ``Final Answer:`` followed by exactly one
    bare/parenthesized label (optionally terminal-period punctuated), a balanced
    Markdown-wrapped version of those forms, ``\\boxed{A}``, or ``\\(A\\)``.
    Repeated identical declarations are allowed; any substantive non-marker
    content after the first declaration is rejected. Relaxed mode tries one
    standalone terminal label in those same forms only if no explicit marker
    appears and the response has no suspected prompt/options echo.
    """
    if mode not in (STRICT, RELAXED):
        raise ValueError(f"unknown parsing mode: {mode}")
    valid = labels_from_choices(choices)
    if text is None:
        return ParseResult(None, "missing", "none", (), "null_response")
    if not isinstance(text, str) or not text.strip():
        return ParseResult(None, "missing", "none", (), "empty_response")
    explicit = _parse_explicit(text, valid)
    if mode == STRICT or explicit.status != "missing":
        return explicit
    if _has_prompt_echo(text, valid):
        return ParseResult(None, "missing", "terminal_line_fallback", (), "prompt_echo_without_explicit_answer")
    return _parse_terminal(text, valid)
