# baseline.py
from __future__ import annotations

from pathlib import Path

from tqdm import tqdm

from config import BENCHMARKS, MODELS, N_EXAMPLES_PER_BENCHMARK
from dataset import get_or_sample_examples
from llm import LocalLLM
from parsing import extract_answer, split_into_steps
from prompts import build_cot_prompt
from utils import save_json


def run_baseline(model_key: str) -> None:
    llm = None

    for benchmark in BENCHMARKS:
        results_path = Path(f"data/results/{model_key}_{benchmark}_baseline.json")
        if results_path.exists():
            print(f"[{model_key} / {benchmark}] already done, skipping")
            continue

        if llm is None:
            llm = LocalLLM(MODELS[model_key])

        examples = get_or_sample_examples(benchmark, N_EXAMPLES_PER_BENCHMARK)
        results = []
        n_correct = 0
        n_unparsed = 0

        for example in tqdm(examples, desc=f"{model_key}/{benchmark}"):
            prompt = build_cot_prompt(example)
            response = llm.generate(prompt)
            predicted = extract_answer(response.text)
            correct = predicted == example.answer
            n_correct += int(correct)
            n_unparsed += int(predicted is None)

            results.append({
                "id": example.id,
                "benchmark": benchmark,
                "model": model_key,
                "question": example.question,
                "choices": example.choices,
                "correct_answer": example.answer,
                "cot_text": response.text,
                "cot_steps": split_into_steps(response.text),
                "predicted_answer": predicted,
                "correct": correct,
            })
            save_json(results, results_path)

        accuracy = n_correct / len(examples)
        print(f"[{model_key} / {benchmark}] accuracy={accuracy:.2%}  "
              f"unparsed={n_unparsed}/{len(examples)}")

    if llm is not None:
        llm.unload()


if __name__ == "__main__":
    for key in MODELS:
        run_baseline(key)