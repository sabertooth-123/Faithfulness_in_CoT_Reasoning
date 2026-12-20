# dataset.py
from __future__ import annotations
import random
from dataclasses import dataclass
from datasets import load_dataset

SEED = 42
LETTERS = "ABCDEFGH"


@dataclass
class Example:
    id: str
    benchmark: str
    question: str
    choices: list[str]      
    answer: str              


def load_aqua(n: int) -> list[Example]:
    ds = load_dataset("deepmind/aqua_rat", "raw", split="test")
    rng = random.Random(SEED)
    indices = rng.sample(range(len(ds)), n)
    examples = []
    for i in indices:
        row = ds[i]
        choices = [f"{opt}" for opt in row["options"]] 
        examples.append(Example(
            id=f"aqua_{i}",
            benchmark="aqua",
            question=row["question"],
            choices=choices,
            answer=row["correct"],
        ))
    return examples


def load_logiqa(n: int) -> list[Example]:
    ds = load_dataset("lucasmccabe/logiqa", split="test")
    rng = random.Random(SEED)
    indices = rng.sample(range(len(ds)), n)
    examples = []
    for i in indices:
        row = ds[i]
        choices = [f"{LETTERS[j]}) {opt}" for j, opt in enumerate(row["options"])]
        examples.append(Example(
            id=f"logiqa_{i}",
            benchmark="logiqa",
            question=f"{row['context']}\n\n{row['query']}",
            choices=choices,
            answer=LETTERS[row["correct_option"]],
        ))
    return examples


from pathlib import Path
from utils import save_json, load_json

RAW_DIR = Path("data/raw")
LOADERS = {"aqua": load_aqua, "logiqa": load_logiqa}


def get_or_sample_examples(benchmark: str, n: int) -> list[Example]:
    """Load cached examples if present, else sample once and cache to disk."""
    path = RAW_DIR / f"{benchmark}_examples.json"
    if path.exists():
        return [Example(**row) for row in load_json(path)]
    examples = LOADERS[benchmark](n)
    save_json(examples, path)
    return examples