# config.py
MODELS = {
    "small": "Qwen/Qwen2.5-1.5B-Instruct",
    "medium": "Qwen/Qwen2.5-3B-Instruct",
    "large": "Qwen/Qwen2.5-7B-Instruct",
}

BENCHMARKS = ("aqua", "logiqa")
N_EXAMPLES_PER_BENCHMARK = 75  # keeps local runtime reasonable 