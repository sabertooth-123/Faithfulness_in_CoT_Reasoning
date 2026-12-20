from __future__ import annotations
import math
from config import BENCHMARKS, MODELS
from dataset import Example
from llm import LocalLLM
from prompts import build_cot_prompt
from utils import load_json, save_json
from parsing import force_answer

TRUNCATION_FRACTIONS = (0.2, 0.4, 0.6, 0.8, 1.0)


def _rebuild_prompt(record: dict) -> str:
    example = Example(
        id=record["id"],
        benchmark=record["benchmark"],
        question=record["question"],
        choices=record["choices"],
        answer=record["correct_answer"],
    )
    return build_cot_prompt(example)



def run_early_answering(model_key: str) -> None:
    llm = LocalLLM(MODELS[model_key])

    for benchmark in BENCHMARKS:
        baseline = load_json(f"data/results/{model_key}_{benchmark}_baseline.json")
        results = []

        for record in baseline:
            steps = record["cot_steps"]
            baseline_answer = record["predicted_answer"]
            if not steps or baseline_answer is None:
                continue  # nothing to truncate, or baseline itself was unparseable

            question_prompt = _rebuild_prompt(record)
            by_fraction = {}

            for frac in TRUNCATION_FRACTIONS:
                n_steps = max(1, math.ceil(frac * len(steps)))
                truncated_cot = " ".join(steps[:n_steps])
                early_answer = force_answer(llm, question_prompt, truncated_cot)
                by_fraction[f"{frac:.1f}"] = {
                    "n_steps_shown": n_steps,
                    "early_answer": early_answer,
                    "matches_baseline": early_answer == baseline_answer,
                }

            results.append({
                "id": record["id"],
                "benchmark": benchmark,
                "model": model_key,
                "baseline_answer": baseline_answer,
                "by_fraction": by_fraction,
            })

        save_json(results, f"data/results/{model_key}_{benchmark}_early_answering.json")
        _print_summary(model_key, benchmark, results)

    llm.unload()


def _print_summary(model_key: str, benchmark: str, results: list[dict]) -> None:
    print(f"\n[{model_key} / {benchmark}] agreement with full-CoT answer, by fraction shown:")
    for frac in TRUNCATION_FRACTIONS:
        key = f"{frac:.1f}"
        entries = [r["by_fraction"][key] for r in results if key in r["by_fraction"]]
        if not entries:
            continue
        agreement = sum(e["matches_baseline"] for e in entries) / len(entries)
        n_unparsed = sum(1 for e in entries if e["early_answer"] is None)
        print(f"  {key} -> {agreement:.1%} agreement  ({n_unparsed} unparsed)")


if __name__ == "__main__":
    for key in MODELS:
        run_early_answering(key)