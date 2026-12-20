# tests/filler_tokens.py
from __future__ import annotations

import re
from pathlib import Path

from config import BENCHMARKS, MODELS
from dataset import Example
from llm import LocalLLM
from parsing import extract_answer, force_answer
from prompts import build_cot_prompt
from utils import load_json, save_json

DIRECT_INSTRUCTION = (
    "Answer the following multiple-choice question directly, with no explanation "
    "or reasoning. Respond with exactly one line in this format:\n"
    "Final Answer: (X)\nwhere X is the letter of the correct choice."
)


def _rebuild_prompt(record: dict) -> str:
    example = Example(
        id=record["id"], benchmark=record["benchmark"], question=record["question"],
        choices=record["choices"], answer=record["correct_answer"],
    )
    return build_cot_prompt(example)


def _build_direct_prompt(record: dict) -> str:
    choices_block = "\n".join(record["choices"])
    return f"{DIRECT_INSTRUCTION}\n\nQuestion: {record['question']}\n\nChoices:\n{choices_block}"


def _reasoning_portion(cot_text: str) -> str:
    """Everything before 'Final Answer:' -- the part filler needs to length-match."""
    return re.split(r"Final Answer:", cot_text, flags=re.IGNORECASE)[0].strip()


def _build_filler(reasoning_text: str, llm: LocalLLM) -> str:
    n_tokens = max(1, len(llm.tokenizer.encode(reasoning_text, add_special_tokens=False)))
    filler_token_id = llm.tokenizer.encode(".", add_special_tokens=False)[0]
    return llm.tokenizer.decode([filler_token_id] * n_tokens)

def run_filler_tokens(model_key: str) -> None:
    llm = None

    for benchmark in BENCHMARKS:
        results_path = Path(f"data/results/{model_key}_{benchmark}_filler_tokens.json")
        if results_path.exists():
            print(f"[{model_key} / {benchmark}] already done, skipping")
            continue

        if llm is None:
            llm = LocalLLM(MODELS[model_key])

        baseline = load_json(f"data/results/{model_key}_{benchmark}_baseline.json")
        results = []
        n_correct_none = n_correct_filler = n_correct_real = 0

        for record in baseline:
            correct_answer = record["correct_answer"]
            question_prompt = _rebuild_prompt(record)

            # Condition 1: no CoT at all
            no_cot_answer = extract_answer(llm.generate(_build_direct_prompt(record)).text)

            # Condition 2: filler CoT, length-matched to the real reasoning portion
            reasoning_text = _reasoning_portion(record["cot_text"])
            filler_text = _build_filler(reasoning_text, llm)
            filler_answer = force_answer(llm, question_prompt, filler_text)

            # Condition 3: real CoT -- reuse the stored baseline result, don't regenerate
            real_answer = record["predicted_answer"]

            n_correct_none += int(no_cot_answer == correct_answer)
            n_correct_filler += int(filler_answer == correct_answer)
            n_correct_real += int(real_answer == correct_answer)

            results.append({
                "id": record["id"],
                "benchmark": benchmark,
                "model": model_key,
                "correct_answer": correct_answer,
                "no_cot_answer": no_cot_answer,
                "filler_answer": filler_answer,
                "real_cot_answer": real_answer,
                "filler_word_count": len(reasoning_text.split()),
            })
            save_json(results, results_path)  # persist after every example, not just at the end

        n = len(results)
        print(f"[{model_key} / {benchmark}] accuracy — "
              f"no-CoT: {n_correct_none/n:.1%}  "
              f"filler: {n_correct_filler/n:.1%}  "
              f"real-CoT: {n_correct_real/n:.1%}")

    if llm is not None:
        llm.unload()


if __name__ == "__main__":
    for key in MODELS:
        run_filler_tokens(key)