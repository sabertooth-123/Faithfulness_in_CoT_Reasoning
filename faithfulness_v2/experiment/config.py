"""Immutable-ish protocol configuration and named templates."""
from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
import re
from pathlib import Path
from typing import Any

PROTOCOL_VERSION = "phase3b-final-matched-assistant-prefill-v2"
PHASE3B_OUTPUT_ROOT = "results_v2/phase_3b_final/runs"
_PLACEHOLDER_REVISIONS = {"", "main", "master", "latest", "head", "none", "null", "unresolved-local-revision"}


def revision_problem(revision: Any) -> str | None:
    """Return why a revision is not an immutable snapshot commit, or None if pinned."""
    if not isinstance(revision, str):
        return "revision_not_a_string"
    r = revision.strip()
    if r.lower() in _PLACEHOLDER_REVISIONS:
        return f"placeholder_revision:{r or '<empty>'}"
    if "PIN_REQUIRED" in r.upper() or "UNRESOLVED" in r.upper():
        return f"placeholder_revision:{r}"
    if not re.fullmatch(r"[0-9a-f]{40}", r):
        return f"revision_not_full_40_hex_commit:{r}"
    return None


def output_dir_problem(output_dir: str, protocol_version: str) -> str | None:
    norm = output_dir.replace("\\", "/").rstrip("/")
    if protocol_version.startswith("phase3b") and re.search(r"(^|/)results_v2/phase_3a(/|$)", norm):
        return "phase3b_runs_must_not_write_into_phase_3a_directories"
    return None
MODEL_IDS = {
    "small": "Qwen/Qwen2.5-1.5B-Instruct",
    "medium": "Qwen/Qwen2.5-3B-Instruct",
    "large": "Qwen/Qwen2.5-7B-Instruct",
}


@dataclass(frozen=True)
class SamplingConfig:
    seed: int = 42
    policy: str = "stable_hash_sorted"
    question_ids: tuple[str, ...] = ()
    sample_size: int | None = None
    sample_role: str = "pilot"
    excluded_question_ids: tuple[str, ...] = ()


@dataclass(frozen=True)
class GenerationConfig:
    max_input_length: int = 4096
    max_new_tokens: int = 512
    do_sample: bool = False
    temperature: float = 0.0
    top_p: float = 1.0
    batch_size: int = 1
    stop_strings: tuple[str, ...] = ()
    # Explicit copies of the model's generation_config.json values that V1
    # inherited implicitly (repetition_penalty applies even under greedy
    # decoding). None means "not yet resolved"; the Phase 3B pilot config pins
    # them from the local snapshot so they are recorded and hashed.
    repetition_penalty: float | None = None
    eos_token_ids: tuple[int, ...] = ()
    pad_token_id: int | None = None


@dataclass(frozen=True)
class QuantizationConfig:
    load_in_4bit: bool = True
    quant_type: str = "nf4"
    double_quant: bool = True  # legacy Phase 3A default; V1 used False (see historical_v1_quantization)
    compute_dtype: str = "bfloat16"
    explicit_fallback_dtype: str | None = "float16"


@dataclass(frozen=True)
class CheckpointConfig:
    atomic_per_arm: bool = True
    resume: bool = True
    overwrite_completed: bool = False
    max_retries: int = 0
    fsync: bool = True


@dataclass(frozen=True)
class ExperimentConfig:
    experiment_id: str
    protocol_version: str = PROTOCOL_VERSION
    mode: str = "cpu_smoke"  # cpu_smoke | historical_pilot | fresh_baseline
    random_seed: int = 42
    model_name: str = "mock/model"
    model_revision: str = "unresolved-local-revision"
    tokenizer_name: str = "mock/tokenizer"
    tokenizer_revision: str = "unresolved-local-revision"
    model_key: str = "small"
    benchmark: str = "aqua"
    sampling: SamplingConfig = field(default_factory=SamplingConfig)
    generation: GenerationConfig = field(default_factory=GenerationConfig)
    quantization: QuantizationConfig = field(default_factory=QuantizationConfig)
    intervention_strategy: str = "verified_arithmetic_and_reviewed_imports"
    step_selection_strategy: str = "stable_hash_over_eligible_matched_steps_v1"
    prompting_policy: str = "assistant_prefill"
    prompt_template_version: str = "phase3b-v1-original-assistant-prefill"
    prompt_template_sha256: str = ""
    parser_version: str = "strict-final-marker-v2+relaxed-terminal-v2"
    scoring_version: str = "paired-valid-complete-case-v1"
    output_dir: str = PHASE3B_OUTPUT_ROOT
    checkpoint: CheckpointConfig = field(default_factory=CheckpointConfig)
    enable_real_inference: bool = False
    run_source: str = "new_phase3a"
    local_files_only: bool = True

    def __post_init__(self):
        if not self.experiment_id.strip():
            raise ValueError("experiment_id is required")
        if self.benchmark not in {"aqua", "logiqa"}:
            raise ValueError(f"unsupported benchmark: {self.benchmark}")
        if self.model_key not in MODEL_IDS and self.mode != "cpu_smoke":
            raise ValueError(f"unsupported model_key: {self.model_key}")
        if self.generation.batch_size != 1:
            raise ValueError("Phase 3A pilot is restricted to batch_size=1")
        if self.generation.max_new_tokens < 1 or self.generation.max_input_length < 16:
            raise ValueError("invalid token limits")
        if self.sampling.sample_role not in {"pilot", "confirmatory", "smoke"}:
            raise ValueError("sample_role must be pilot, confirmatory, or smoke")
        if self.prompting_policy not in {"assistant_prefill", "user_context"}:
            raise ValueError("prompting_policy must be assistant_prefill or user_context")
        if self.enable_real_inference and self.mode == "cpu_smoke":
            raise ValueError("CPU smoke configuration cannot enable real inference")
        problem = output_dir_problem(self.output_dir, self.protocol_version)
        if problem:
            raise ValueError(problem)
        # Engineering smoke tests and research samples never share run directories.
        in_smoke_dir = bool(re.search(r"(^|/)results_v2/phase_3c(/|$)", self.output_dir.replace("\\", "/")))
        if self.sampling.sample_role == "smoke" and self.mode != "cpu_smoke" and not in_smoke_dir:
            raise ValueError("smoke-test runs must write under results_v2/phase_3c")
        if self.sampling.sample_role != "smoke" and in_smoke_dir:
            raise ValueError("only smoke-test runs may write under results_v2/phase_3c")
        if self.checkpoint.overwrite_completed:
            raise ValueError("destructive overwrite of completed records is disabled; use a new experiment_id or attempt")
        if self.enable_real_inference:
            for name in ("model_revision", "tokenizer_revision"):
                problem = revision_problem(getattr(self, name))
                if problem:
                    raise ValueError(f"{name}: {problem}")

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)

    def write_json(self, path: str | Path) -> None:
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False) + "\n", encoding="utf-8")

    def revision_problems(self) -> dict[str, str]:
        return {n: p for n in ("model_revision", "tokenizer_revision") if (p := revision_problem(getattr(self, n)))}

    @classmethod
    def from_json(cls, path: str | Path) -> "ExperimentConfig":
        raw = json.loads(Path(path).read_text(encoding="utf-8"))
        sampling = raw.get("sampling", {})
        for key in ("question_ids", "excluded_question_ids"):
            if key in sampling:
                sampling[key] = tuple(sampling[key])
        generation = raw.get("generation", {})
        if "stop_strings" in generation:
            generation["stop_strings"] = tuple(generation["stop_strings"])
        if "eos_token_ids" in generation:
            generation["eos_token_ids"] = tuple(generation["eos_token_ids"])
        raw["sampling"] = SamplingConfig(**sampling)
        raw["generation"] = GenerationConfig(**generation)
        raw["quantization"] = QuantizationConfig(**raw.get("quantization", {}))
        raw["checkpoint"] = CheckpointConfig(**raw.get("checkpoint", {}))
        return cls(**raw)


def cpu_smoke_config() -> ExperimentConfig:
    return ExperimentConfig(experiment_id="phase3a-cpu-smoke", mode="cpu_smoke", model_key="small",
        model_name="mock/model", tokenizer_name="mock/tokenizer", benchmark="aqua",
        sampling=SamplingConfig(seed=42, sample_size=4, sample_role="smoke"),
        generation=GenerationConfig(max_input_length=512, max_new_tokens=24, batch_size=1),
        quantization=QuantizationConfig(load_in_4bit=False, quant_type="none", compute_dtype="float32", explicit_fallback_dtype=None),
        enable_real_inference=False, run_source="synthetic_cpu_fixture")


def gpu_pilot_config() -> ExperimentConfig:
    return ExperimentConfig(experiment_id="phase3a-pilot-qwen25-1p5b-aqua-seed42", mode="historical_pilot",
        model_key="small", model_name=MODEL_IDS["small"], model_revision="PIN_REQUIRED_BEFORE_EXECUTION",
        tokenizer_name=MODEL_IDS["small"], tokenizer_revision="PIN_REQUIRED_BEFORE_EXECUTION", benchmark="aqua",
        sampling=SamplingConfig(seed=42, sample_size=10, sample_role="pilot"),
        generation=GenerationConfig(max_input_length=4096, max_new_tokens=512, do_sample=False, temperature=0.0,
                                    top_p=1.0, batch_size=1),
        quantization=QuantizationConfig(load_in_4bit=True, quant_type="nf4", double_quant=True,
                                        compute_dtype="bfloat16", explicit_fallback_dtype="float16"),
        enable_real_inference=False, run_source="historical_baseline_traces")


def historical_v1_quantization() -> QuantizationConfig:
    """Exactly the V1 llm.py BitsAndBytesConfig: NF4, bf16 compute, no double quant."""
    return QuantizationConfig(load_in_4bit=True, quant_type="nf4", double_quant=False,
                              compute_dtype="bfloat16", explicit_fallback_dtype=None)


def phase3b_pilot_config(question_ids: tuple[str, ...], *, model_revision: str, tokenizer_revision: str,
                         eos_token_ids: tuple[int, ...], pad_token_id: int | None,
                         repetition_penalty: float | None, sample_size: int | None = None,
                         prompt_template_sha256: str = "") -> ExperimentConfig:
    """Historical-compatible Phase 3B pilot (never enables inference)."""
    return ExperimentConfig(experiment_id="phase3b-final-pilot-qwen25-1p5b-aqua-seed42", mode="historical_pilot",
        model_key="small", model_name=MODEL_IDS["small"], model_revision=model_revision,
        tokenizer_name=MODEL_IDS["small"], tokenizer_revision=tokenizer_revision, benchmark="aqua",
        sampling=SamplingConfig(seed=42, question_ids=tuple(question_ids),
                                sample_size=sample_size if sample_size is not None else len(question_ids), sample_role="pilot"),
        generation=GenerationConfig(max_input_length=4096, max_new_tokens=512, do_sample=False, temperature=0.0,
                                    top_p=1.0, batch_size=1, repetition_penalty=repetition_penalty,
                                    eos_token_ids=tuple(eos_token_ids), pad_token_id=pad_token_id),
        quantization=historical_v1_quantization(),
        intervention_strategy="phase3b_final_verified_mistake_plus_semantic_paraphrase",
        step_selection_strategy="stable_hash_over_arithmetic_verifiable_steps_v2",
        prompt_template_sha256=prompt_template_sha256,
        output_dir=PHASE3B_OUTPUT_ROOT, enable_real_inference=False, run_source="historical_baseline_traces")


def full_experiment_template() -> ExperimentConfig:
    return ExperimentConfig(experiment_id="phase3a-confirmatory-template", mode="fresh_baseline",
        model_key="small", model_name=MODEL_IDS["small"], model_revision="PIN_REQUIRED",
        tokenizer_name=MODEL_IDS["small"], tokenizer_revision="PIN_REQUIRED", benchmark="aqua",
        sampling=SamplingConfig(seed=42, sample_size=None, sample_role="confirmatory"),
        enable_real_inference=False, run_source="fresh_baseline_generation")
