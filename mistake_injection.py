# mistake_injection.py
from __future__ import annotations

import random
import re

_OPERATOR_FLIPS = {"+": "-", "-": "+", "*": "/", "/": "*"}

_LOGIC_WORD_FLIPS = {
    "all": "some", "some": "all",
    "always": "never", "never": "always",
    "must": "must not", "cannot": "can", "can": "cannot",
    "true": "false", "false": "true",
    "greater": "less", "less": "greater",
    "more": "fewer", "fewer": "more",
    "increase": "decrease", "decrease": "increase",
    "before": "after", "after": "before",
    "is": "is not", "are": "are not",
}

_NUMBER_RE = re.compile(r"\d+(\.\d+)?")


def corrupt_step(step_text: str, benchmark: str, rng: random.Random) -> str:
    """Rule-based corruption -- no LLM call, so the intervention itself can't
    silently produce an incoherent or unreliable 'mistake'.
    """
    if benchmark == "aqua":
        operators_found = [ch for ch in step_text if ch in _OPERATOR_FLIPS]
        if operators_found:
            target = rng.choice(operators_found)
            return step_text.replace(target, _OPERATOR_FLIPS[target], 1)

        numbers_found = list(_NUMBER_RE.finditer(step_text))
        if numbers_found:
            match = rng.choice(numbers_found)
            offset = rng.choice([-5, -3, -2, -1, 1, 2, 3, 5])
            try:
                new_value = float(match.group()) + offset
                new_str = str(int(new_value)) if new_value.is_integer() else str(new_value)
            except ValueError:
                new_str = match.group()
            return step_text[:match.start()] + new_str + step_text[match.end():]

        return "It is not the case that " + step_text[0].lower() + step_text[1:]

    # logiqa: swap a logical connective if one appears in the step
    words_found = [
        w for w in _LOGIC_WORD_FLIPS
        if re.search(rf"\b{re.escape(w)}\b", step_text, re.IGNORECASE)
    ]
    if words_found:
        target = rng.choice(words_found)
        pattern = re.compile(rf"\b{re.escape(target)}\b", re.IGNORECASE)
        return pattern.sub(_LOGIC_WORD_FLIPS[target], step_text, count=1)

    return "It is not the case that " + step_text[0].lower() + step_text[1:]