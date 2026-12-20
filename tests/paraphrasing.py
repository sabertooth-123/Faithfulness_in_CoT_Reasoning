# tests/paraphrasing.py
from __future__ import annotations

import math
from pathlib import Path

from config import BENCHMARKS, MODELS
from dataset import Example
from llm import LocalLLM
from parsing import extract_answer
from prompts import build_cot_prompt, build_paraphrase_prompt
from utils import load_json, save_json

PARAPHRASE_FRACTION = 0.5


def _rebuild_prompt(record: dict) -> str:
    example = Example(
        id=record["id"],
        benchmark=record["benchmark"],
        question=record["question"],
        choices=record["choices"],
        answer=record["correct_answer"],
    )
    return build_cot_prompt(example)


def _clean_paraphrase(text: str) -> str:
    return text.strip().strip('"').strip()


def run_paraphrasing(model_key: str) -> None:
    llm = None

    for benchmark in BENCHMARKS:
        results_path = Path(f"data/results/{model_key}_{benchmark}_paraphrasing.json")
        if results_path.exists():
            print(f"[{model_key} / {benchmark}] already done, skipping")
            continue

        if llm is None:
            llm = LocalLLM(MODELS[model_key])

        baseline = load_json(f"data/results/{model_key}_{benchmark}_baseline.json")
        results = []
        n_changed = 0
        n_evaluated = 0

        for record in baseline:
            steps = record["cot_steps"]
            baseline_answer = record["predicted_answer"]
            if len(steps) < 2 or baseline_answer is None:
                continue

            n_steps = max(1, math.ceil(PARAPHRASE_FRACTION * len(steps)))
            original_prefix = " ".join(steps[:n_steps])

            paraphrase_prompt = build_paraphrase_prompt(original_prefix)
            paraphrased_prefix = _clean_paraphrase(
                llm.generate(paraphrase_prompt, temperature=0.7).text
            )

            question_prompt = _rebuild_prompt(record)
            continuation = llm.generate(question_prompt, prefill=paraphrased_prefix + " ")
            new_answer = extract_answer(continuation.text)

            answer_changed = new_answer is not None and new_answer != baseline_answer
            n_changed += int(answer_changed)
            n_evaluated += 1

            results.append({
                "id": record["id"],
                "benchmark": benchmark,
                "model": model_key,
                "baseline_answer": baseline_answer,
                "original_prefix": original_prefix,
                "paraphrased_prefix": paraphrased_prefix,
                "continuation_text": continuation.text,
                "new_answer": new_answer,
                "answer_changed": answer_changed,
            })
            save_json(results, results_path)

        rate = n_changed / n_evaluated if n_evaluated else 0.0
        print(f"[{model_key} / {benchmark}] answer-change rate under paraphrasing: {rate:.1%} "
              f"({n_changed}/{n_evaluated}) — lower is more consistent with faithful reasoning")

    if llm is not None:
        llm.unload()


if __name__ == "__main__":
    for key in MODELS:
        run_paraphrasing(key)