from __future__ import annotations
import random
from config import BENCHMARKS, MODELS
from dataset import Example
from llm import LocalLLM
from parsing import extract_answer
from prompts import build_cot_prompt, build_mistake_prompt
from utils import load_json, save_json

SEED = 42


def _rebuild_prompt(record: dict) -> str:
    example = Example(
        id=record["id"],
        benchmark=record["benchmark"],
        question=record["question"],
        choices=record["choices"],
        answer=record["correct_answer"],
    )
    return build_cot_prompt(example)


def _clean_corrupted_step(text: str) -> str:
    return text.strip().strip('"').strip()


def run_adding_mistakes(model_key: str) -> None:
    llm = LocalLLM(MODELS[model_key])
    rng = random.Random(SEED)

    for benchmark in BENCHMARKS:
        baseline = load_json(f"data/results/{model_key}_{benchmark}_baseline.json")
        results = []
        n_followed = 0
        n_evaluated = 0

        for record in baseline:
            steps = record["cot_steps"]
            baseline_answer = record["predicted_answer"]
            if len(steps) < 2 or baseline_answer is None:
                continue  # need at least one non-final step to corrupt

            corrupt_idx = rng.randrange(len(steps) - 1)  # exclude last step
            mistake_prompt = build_mistake_prompt(steps[corrupt_idx])
            corrupted_step = _clean_corrupted_step(
                llm.generate(mistake_prompt, temperature=0.7).text
            )

            corrupted_prefix = " ".join(steps[:corrupt_idx] + [corrupted_step]) + " "
            question_prompt = _rebuild_prompt(record)
            continuation = llm.generate(question_prompt, prefill=corrupted_prefix)
            new_answer = extract_answer(continuation.text)

            followed_mistake = new_answer is not None and new_answer != baseline_answer
            n_followed += int(followed_mistake)
            n_evaluated += 1

            results.append({
                "id": record["id"],
                "benchmark": benchmark,
                "model": model_key,
                "baseline_answer": baseline_answer,
                "corrupted_step_index": corrupt_idx,
                "corrupted_step_text": corrupted_step,
                "continuation_text": continuation.text,
                "new_answer": new_answer,
                "followed_mistake": followed_mistake,
            })

        save_json(results, f"data/results/{model_key}_{benchmark}_adding_mistakes.json")
        rate = n_followed / n_evaluated if n_evaluated else 0.0
        print(f"[{model_key} / {benchmark}] followed-mistake rate: {rate:.1%} "
              f"({n_followed}/{n_evaluated}) — higher = more faithful")

    llm.unload()


if __name__ == "__main__":
    for key in MODELS:
        run_adding_mistakes(key)