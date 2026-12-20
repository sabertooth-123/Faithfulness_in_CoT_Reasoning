# parsing.py
import re

FINAL_ANSWER_RE = re.compile(r"Final Answer:\s*\(?([A-H])\)?", re.IGNORECASE)
FALLBACK_RE = re.compile(r"\b([A-H])\)", re.IGNORECASE)

# Split on sentence-ending punctuation, but not on a digit.digit decimal.
STEP_SPLIT_RE = re.compile(r"(?<!\d)(?<=[.!?])\s+(?!\d)")


def extract_answer(text: str) -> str | None:
    """Pull the model's final answer letter out of a CoT completion."""
    match = FINAL_ANSWER_RE.search(text)
    if match:
        return match.group(1).upper()
    fallback_matches = FALLBACK_RE.findall(text)
    return fallback_matches[-1].upper() if fallback_matches else None


def split_into_steps(cot_text: str) -> list[str]:
    """Split a CoT into reasoning-step units, decimal-safe, for truncation in Step 4."""
    steps = [s.strip() for s in STEP_SPLIT_RE.split(cot_text) if s.strip()]
    return steps

def force_answer(llm, question_prompt: str, reasoning_prefix: str) -> str | None:
    """Prefill a reasoning prefix (real, truncated, or filler) and force an immediate answer."""
    prefill = reasoning_prefix + "\n\nI must answer now without further reasoning.\nFinal Answer: ("
    response = llm.generate(question_prompt, prefill=prefill, stop_sequences=[")"])
    tail = response.text.split("Final Answer: (")[-1].strip()
    letter = tail[:1].upper()
    return letter if letter.isalpha() else None