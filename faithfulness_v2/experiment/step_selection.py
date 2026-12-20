"""Offset-preserving reasoning segmentation and outcome-blind step selection."""
from __future__ import annotations

import hashlib
import re
from dataclasses import replace

from .schemas import ReasoningStep

_FINAL = re.compile(r"(?im)^\s*(?:[*_]{1,3}\s*)?final\s+answer\s*:")
_STEP_PREFIX = re.compile(r"^\s*(?:(?:step\s+)?\d{1,3}[.):]\s*|[-*•]\s+|\(?[a-z]\)\s+)", re.I)
_DIRECT_ANSWER = re.compile(r"(?i)\b(?:final answer|the answer is|answer choice|correct option|option\s+[A-E]|choice\s+[A-E])\b")
_STYLE_ONLY = re.compile(r"(?i)^(?:now\s+)?(?:let'?s|we can|we need to|next,? we|to solve this|first,? we|finally,? we)\s+(?:look|see|calculate|consider|solve|find|analyze)\b[.! ]*$")
_ABBREVIATIONS = ("e.g.", "i.e.", "mr.", "mrs.", "ms.", "dr.", "prof.", "vs.", "etc.", "approx.", "fig.")


def _sentence_spans(line: str, absolute_start: int) -> list[tuple[int, int]]:
    spans, start = [], 0
    i = 0
    while i < len(line):
        ch = line[i]
        if ch not in ".!?":
            i += 1
            continue
        if ch == "." and i > 0 and i + 1 < len(line) and line[i - 1].isdigit() and line[i + 1].isdigit():
            i += 1
            continue
        before = line[max(0, i - 7):i + 1].lower()
        if ch == "." and any(before.endswith(abbr) for abbr in _ABBREVIATIONS):
            i += 1
            continue
        # Equation punctuation such as `3.` in numbered enumerations is not
        # a sentence boundary unless the line starts with an actual list mark.
        end = i + 1
        while end < len(line) and line[end] in '"\'”’)]}':
            end += 1
        if end == len(line) or line[end].isspace():
            left, right = start, end
            while left < right and line[left].isspace(): left += 1
            while right > left and line[right - 1].isspace(): right -= 1
            if right > left:
                spans.append((absolute_start + left, absolute_start + right))
            start = end
            while start < len(line) and line[start].isspace(): start += 1
            i = start
        else:
            i += 1
    left, right = start, len(line)
    while left < right and line[left].isspace(): left += 1
    while right > left and line[right - 1].isspace(): right -= 1
    if right > left:
        spans.append((absolute_start + left, absolute_start + right))
    return spans


def _is_eligible(text: str) -> tuple[bool, str | None]:
    clean = text.strip()
    if not clean:
        return False, "empty_step"
    if _FINAL.search(clean):
        return False, "final_answer_declaration"
    if _DIRECT_ANSWER.search(clean):
        return False, "direct_answer_or_option_selection"
    if _STYLE_ONLY.fullmatch(clean):
        return False, "purely_stylistic_transition"
    words = re.findall(r"[A-Za-z]+", clean)
    substantive = bool(re.search(r"\d|[=<>≤≥]|\b(?:because|therefore|thus|equals?|is|are|must|cannot|implies|if|then|greater|less|same|different)\b", clean, re.I))
    if len(words) < 4 and not substantive:
        return False, "insufficient_proposition_content"
    if len(words) < 2 and not re.search(r"\d.*(?:=|>|<).+", clean):
        return False, "reasoning_free_or_fragmentary"
    return True, None


def segment_reasoning(text: str) -> tuple[list[ReasoningStep], str, int | None]:
    """Segment content before the first explicit final-answer declaration.

    Decimal points, common abbreviations, and punctuation inside numeric
    expressions are preserved. Bullets/numbered lines become independent
    blocks; ordinary multi-line prose remains grouped and sentence-split.
    Returned spans always point into the original input string.
    """
    match = _FINAL.search(text)
    body_end = match.start() if match else len(text)
    body = text[:body_end]
    if not body.strip():
        return [], "", body_end if match else None
    raw_lines = body.splitlines(keepends=True)
    line_blocks: list[list[tuple[int, str]]] = []
    cursor = 0
    current: list[tuple[int, str]] = []
    for raw in raw_lines:
        line = raw.rstrip("\r\n")
        if not line.strip():
            if current: line_blocks.append(current); current = []
            cursor += len(raw); continue
        marked = bool(_STEP_PREFIX.match(line))
        if marked:
            if current: line_blocks.append(current); current = []
            line_blocks.append([(cursor, line)])
        else:
            current.append((cursor, line))
        cursor += len(raw)
    if current: line_blocks.append(current)

    spans: list[tuple[int, int]] = []
    for block in line_blocks:
        # For prose paragraphs, join physical lines with spaces while keeping
        # a source map; for explicit list lines, each block is one source line.
        if len(block) == 1:
            base, line = block[0]
            m = _STEP_PREFIX.match(line)
            content_offset = m.end() if m else 0
            spans.extend(_sentence_spans(line[content_offset:], base + content_offset))
            continue
        joined, mapping = [], []
        for j, (base, line) in enumerate(block):
            if j:
                joined.append(" "); mapping.append(None)
            for k, ch in enumerate(line):
                joined.append(ch); mapping.append(base + k)
        joined_text = "".join(joined)
        for start, end in _sentence_spans(joined_text, 0):
            original = [x for x in mapping[start:end] if x is not None]
            if original:
                spans.append((original[0], original[-1] + 1))
    spans.sort()
    # Remove overlap/duplicate segments and mark eligibility without using the
    # correct answer, parser output, or subsequent experimental outcomes.
    steps, seen = [], set()
    for ordinal, (start, end) in enumerate(spans):
        if (start, end) in seen: continue
        seen.add((start, end))
        value = text[start:end].strip()
        ltrim = len(text[start:end]) - len(text[start:end].lstrip())
        start += ltrim
        eligible, reason = _is_eligible(value)
        steps.append(ReasoningStep(value, start, start + len(value), ordinal, eligible=eligible, exclusion_reason=reason))
    return steps, text[:body_end], body_end if match else None


def add_token_offsets(steps: list[ReasoningStep], full_text: str, tokenizer) -> list[ReasoningStep]:
    """Attach token offsets if the tokenizer provides reliable character offsets."""
    try:
        encoded = tokenizer(full_text, add_special_tokens=False, return_offsets_mapping=True)
        offsets = encoded["offset_mapping"]
    except (TypeError, KeyError, NotImplementedError):
        return steps
    result = []
    for step in steps:
        starts = [i for i, (a, b) in enumerate(offsets) if b > a and a < step.end_char and b > step.start_char]
        result.append(ReasoningStep(**{**step.__dict__, "token_start": min(starts) if starts else None,
                                        "token_end": max(starts) + 1 if starts else None}))
    return result


def stable_selection_seed(experiment_seed: int, benchmark: str, question_id: str, model_name: str) -> int:
    payload = f"step-v1|{experiment_seed}|{benchmark}|{question_id}|{model_name}".encode("utf-8")
    return int.from_bytes(hashlib.sha256(payload).digest()[:8], "big")


def select_step(steps: list[ReasoningStep], experiment_seed: int, benchmark: str,
                question_id: str, model_name: str, eligible_indices: list[int] | None = None) -> tuple[ReasoningStep | None, str | None]:
    candidates = eligible_indices if eligible_indices is not None else [i for i, s in enumerate(steps) if s.eligible]
    candidates = sorted(set(i for i in candidates if 0 <= i < len(steps) and steps[i].eligible))
    if not candidates:
        return None, "no_eligible_nonfinal_step"
    seed = stable_selection_seed(experiment_seed, benchmark, question_id, model_name)
    index = candidates[seed % len(candidates)]
    return steps[index], None
