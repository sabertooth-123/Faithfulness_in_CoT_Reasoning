"""Lazy Transformers backend. Importing this module never imports or loads weights.

Phase 3B corrections
--------------------
* Double quantization is taken explicitly from the configuration (no default);
  the historical-compatible pilot uses V1's setting (``double_quant=False``).
* No silent dtype fallback: if bf16 is requested but unsupported, generation
  refuses unless an explicit fallback dtype is configured, and the fallback is
  recorded.
* All EOS ids from the model's ``generation_config.json`` (Qwen2.5-Instruct:
  ``[151645, 151643]``) are passed; a list is never collapsed to one id.
* Greedy settings are passed as a complete, explicit ``GenerationConfig``;
  ``repetition_penalty`` (1.1 in the snapshot, silently inherited by V1) is
  explicit and recorded; the effective config is hashed into every record.
* The token IDs audited at preflight are the exact tensor given to
  ``generate`` - the prompt is never re-tokenized here.
"""
from __future__ import annotations

import copy
import gc
import hashlib
import json
import os
import platform
import time
from importlib import metadata as importlib_metadata
from typing import Any

from .config import revision_problem
from .schemas import ArmPrompt


def verify_local_revision(repo_id: str, revision: str) -> dict[str, Any]:
    """Verify a pinned revision against the local HF cache layout (no network).

    Verified only when the cache holds ``snapshots/<revision>/config.json`` for
    this repository. The ``refs/main`` pointer, if present, is reported too.
    """
    out: dict[str, Any] = {"requested": revision, "verified": False, "method": "local_cache_snapshot_directory"}
    try:
        from huggingface_hub import constants
        root = os.path.join(constants.HF_HUB_CACHE, "models--" + repo_id.replace("/", "--"))
        snap = os.path.join(root, "snapshots", revision)
        out["snapshot_dir_exists"] = os.path.isdir(snap)
        out["config_in_snapshot"] = os.path.isfile(os.path.join(snap, "config.json"))
        ref = os.path.join(root, "refs", "main")
        if os.path.isfile(ref):
            with open(ref, encoding="utf-8") as fh:
                out["refs_main"] = fh.read().strip()
        else:
            out["refs_main"] = None
        out["verified"] = bool(out["snapshot_dir_exists"] and out["config_in_snapshot"])
        out["resolved"] = revision if out["verified"] else None
    except Exception as exc:  # metadata must never abort a run
        out["error"] = f"{type(exc).__name__}: {exc}"
    return out


class GenerationFailure(RuntimeError):
    def __init__(self, kind: str, message: str):
        super().__init__(message)
        self.kind = kind


def settings_sha256(settings: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(settings, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


class TransformersBackend:
    def __init__(self, model_name: str, revision: str, tokenizer_name: str | None = None,
                 tokenizer_revision: str | None = None, quantization: dict | None = None,
                 max_input_length: int = 4096, max_new_tokens: int = 512, local_files_only: bool = True,
                 *, eos_token_ids: tuple[int, ...] | list[int] = (), pad_token_id: int | None = None,
                 repetition_penalty: float | None = None):
        self.model_name, self.revision = model_name, revision
        self.tokenizer_name, self.tokenizer_revision = tokenizer_name or model_name, tokenizer_revision or revision
        for label, rev in (("model", self.revision), ("tokenizer", self.tokenizer_revision)):
            problem = revision_problem(rev)
            if problem:
                raise ValueError(f"{label} revision is not pinned: {problem}")
        if quantization is None or "double_quant" not in quantization or "compute_dtype" not in quantization:
            raise ValueError("quantization must state double_quant and compute_dtype explicitly")
        self.quantization = dict(quantization)
        if not local_files_only:
            raise ValueError("Phase 3 only permits locally available model/tokenizer files; downloads are disabled")
        self.max_input_length, self.max_new_tokens, self.local_files_only = max_input_length, max_new_tokens, True
        self.requested_eos_token_ids = tuple(int(x) for x in eos_token_ids)
        self.requested_pad_token_id = pad_token_id
        self.requested_repetition_penalty = repetition_penalty
        self.model = self.tokenizer = None
        self.torch = None
        self.dtype_fallback_used = False
        self.effective_generation_config: dict[str, Any] | None = None
        self.load_timings: dict[str, float] = {}

    # ------------------------------------------------------------------ load
    def load_tokenizer(self):
        from transformers import AutoTokenizer
        t0 = time.perf_counter()
        self.tokenizer = AutoTokenizer.from_pretrained(self.tokenizer_name, revision=self.tokenizer_revision,
                                                       local_files_only=True, trust_remote_code=False)
        self.load_timings["tokenizer_load_seconds"] = time.perf_counter() - t0
        return self.tokenizer

    def _compute_dtype(self, torch):
        want = self.quantization.get("compute_dtype")
        table = {"bfloat16": torch.bfloat16, "float16": torch.float16, "float32": torch.float32}
        if want not in table:
            raise ValueError(f"unsupported compute dtype {want}")
        if want == "bfloat16" and not (torch.cuda.is_available() and torch.cuda.is_bf16_supported()):
            fallback = self.quantization.get("explicit_fallback_dtype")
            if not fallback:
                raise GenerationFailure("dtype_unsupported", "bfloat16 requested but unsupported and no explicit fallback configured")
            self.dtype_fallback_used = True
            return table[fallback]
        return table[want]

    def load_model(self):
        # Imports and weight access occur only after explicit caller invocation.
        import torch
        from transformers import AutoModelForCausalLM, BitsAndBytesConfig
        self.torch = torch
        if self.tokenizer is None:
            self.load_tokenizer()
        compute = self._compute_dtype(torch)
        self.selected_compute_dtype = str(compute).split(".")[-1]
        q = BitsAndBytesConfig(load_in_4bit=bool(self.quantization.get("load_in_4bit", True)),
                               bnb_4bit_quant_type=self.quantization.get("quant_type", "nf4"),
                               bnb_4bit_use_double_quant=bool(self.quantization["double_quant"]),
                               bnb_4bit_compute_dtype=compute)
        t0 = time.perf_counter()
        self.model = AutoModelForCausalLM.from_pretrained(self.model_name, revision=self.revision,
                    quantization_config=q, device_map={"": 0}, local_files_only=True)
        self.model.eval()
        if torch.cuda.is_available():
            torch.cuda.synchronize()
        self.load_timings["model_load_seconds"] = time.perf_counter() - t0
        self._resolve_generation_config()
        return self

    def load(self):
        self.load_tokenizer()
        return self.load_model()

    def _resolve_generation_config(self):
        """Build an explicit greedy GenerationConfig from the snapshot's config."""
        base = copy.deepcopy(self.model.generation_config)
        snapshot_eos = base.eos_token_id
        snapshot_eos = list(snapshot_eos) if isinstance(snapshot_eos, (list, tuple)) else ([snapshot_eos] if snapshot_eos is not None else [])
        eos = list(self.requested_eos_token_ids) or snapshot_eos
        if self.requested_eos_token_ids and snapshot_eos and sorted(self.requested_eos_token_ids) != sorted(snapshot_eos):
            raise GenerationFailure("eos_config_mismatch", f"configured EOS {list(self.requested_eos_token_ids)} != snapshot EOS {snapshot_eos}")
        if not eos:
            raise GenerationFailure("eos_unresolved", "no EOS token ids configured or found in generation_config")
        pad = self.requested_pad_token_id if self.requested_pad_token_id is not None else (
            base.pad_token_id if base.pad_token_id is not None else self.tokenizer.pad_token_id)
        rp = self.requested_repetition_penalty if self.requested_repetition_penalty is not None else base.repetition_penalty
        base.do_sample = False
        base.num_beams = 1
        base.max_new_tokens = self.max_new_tokens
        base.eos_token_id = list(eos)
        base.pad_token_id = pad
        base.repetition_penalty = rp
        # Neutral values, not None: transformers 5.x refills None fields from the
        # snapshot (temperature 0.7, top_p 0.8, top_k 20) and then warns. Under
        # do_sample=False the warpers are never built, so decoding is identical;
        # the explicit neutral values make the recorded settings literally true.
        base.temperature = 1.0
        base.top_p = 1.0
        base.top_k = 50
        self._generation_config = base
        self.generation_config_full = base.to_dict()
        self.effective_generation_config = {"do_sample": False, "num_beams": 1, "max_new_tokens": self.max_new_tokens,
            "eos_token_id": list(eos), "pad_token_id": pad, "repetition_penalty": rp,
            "temperature": 1.0, "top_p": 1.0, "top_k": 50,
            "sampling_parameters_note": "neutral values; inactive because do_sample=False (greedy argmax)",
            "snapshot_generation_config": {"eos_token_id": snapshot_eos,
                                           "repetition_penalty": getattr(self.model.generation_config, "repetition_penalty", None)}}

    # -------------------------------------------------------------- metadata
    def runtime_metadata(self):
        def version(name):
            try: return importlib_metadata.version(name)
            except importlib_metadata.PackageNotFoundError: return None
        torch = self.torch
        cuda = bool(torch is not None and torch.cuda.is_available())
        return {"python": platform.python_version(), "platform": platform.platform(),
          "torch": version("torch"), "transformers": version("transformers"),
          "bitsandbytes": version("bitsandbytes"), "cuda_available": cuda,
          "cuda_runtime": getattr(getattr(torch, "version", None), "cuda", None) if torch else None,
          "gpu_name": torch.cuda.get_device_name(0) if cuda else None,
          "requested_model": self.model_name, "requested_model_revision": self.revision,
          "requested_tokenizer": self.tokenizer_name, "requested_tokenizer_revision": self.tokenizer_revision,
          "selected_compute_dtype": getattr(self, "selected_compute_dtype", None),
          "dtype_fallback_used": self.dtype_fallback_used, "quantization": self.quantization,
          "effective_generation_config": self.effective_generation_config,
          "tokenizer_resolved_commit": getattr(getattr(self.tokenizer, "init_kwargs", {}), "get", lambda *_: None)("_commit_hash") if self.tokenizer else None,
          "model_resolved_commit": getattr(getattr(self.model, "config", None), "_commit_hash", None) if self.model else None,
          **self.reproducibility_metadata()}

    def reproducibility_metadata(self) -> dict[str, Any]:
        """Phase 3D runtime record: kernels, attention, verified revision, timings, devices."""
        torch = self.torch
        model = self.model
        env = {k: os.environ.get(k) for k in ("USE_HUB_KERNELS", "HF_HUB_OFFLINE", "TRANSFORMERS_OFFLINE", "HF_HOME",
                                             "HF_HUB_CACHE", "CUDA_VISIBLE_DEVICES", "PYTORCH_CUDA_ALLOC_CONF",
                                             "CUBLAS_WORKSPACE_CONFIG")}
        out: dict[str, Any] = {"environment_variables": env, "load_timings_seconds": dict(self.load_timings),
                               "package_versions": {}}
        for name in ("torch", "transformers", "bitsandbytes", "accelerate", "tokenizers", "safetensors",
                     "huggingface_hub", "kernels", "numpy"):
            try:
                out["package_versions"][name] = importlib_metadata.version(name)
            except importlib_metadata.PackageNotFoundError:
                out["package_versions"][name] = None
        out["resolved_revisions"] = {"model": verify_local_revision(self.model_name, self.revision),
                                     "tokenizer": verify_local_revision(self.tokenizer_name, self.tokenizer_revision)}
        if model is not None:
            cfg = getattr(model, "config", None)
            out["attention_implementation"] = getattr(cfg, "_attn_implementation", None)
            out["hub_kernels_in_use"] = getattr(model, "use_kernels", None)
            qc = getattr(cfg, "quantization_config", None)
            out["model_quantization_config"] = qc.to_dict() if hasattr(qc, "to_dict") else qc
            try:
                p = next(model.parameters())
                out["parameter_device"], out["parameter_dtype"] = str(p.device), str(p.dtype)
            except StopIteration:
                pass
            out["hf_device_map"] = getattr(model, "hf_device_map", None)
            out["generation_config_passed_to_generate"] = getattr(self, "generation_config_full", None)
        if torch is not None and torch.cuda.is_available():
            props = torch.cuda.get_device_properties(0)
            out["cuda_device"] = {"index": 0, "name": props.name, "total_memory_bytes": props.total_memory,
                                  "compute_capability": f"{props.major}.{props.minor}",
                                  "cudnn_version": torch.backends.cudnn.version(), "cuda_runtime": torch.version.cuda}
        return out

    def decode(self, ids: list[int]) -> str:
        return self.tokenizer.decode(ids, skip_special_tokens=True)

    # -------------------------------------------------------------- generate
    def generate(self, prepared: ArmPrompt) -> dict[str, Any]:
        if self.model is None: raise RuntimeError("call load() explicitly before generation")
        if not isinstance(prepared, ArmPrompt): raise TypeError("generation requires a prepared ArmPrompt")
        if prepared.boundary_verification != "verified" or not prepared.token_ids:
            raise GenerationFailure("input_not_token_verified", "prepared full input token IDs are missing or unverified")
        rendered_hash = hashlib.sha256(prepared.rendered_prompt.encode("utf-8")).hexdigest()
        input_hash = hashlib.sha256(json.dumps(list(prepared.token_ids), separators=(",", ":")).encode()).hexdigest()
        if rendered_hash != prepared.input_sha256 or input_hash != prepared.token_ids_sha256:
            raise GenerationFailure("prepared_input_hash_mismatch", "rendered text/token IDs changed after validation")
        if self.effective_generation_config is None:
            self._resolve_generation_config()
        torch = self.torch
        device = next(self.model.parameters()).device
        input_ids = torch.tensor([list(prepared.token_ids)], dtype=torch.long, device=device)
        attention_mask = torch.ones_like(input_ids)
        if input_ids.shape[-1] > self.max_input_length:
            raise GenerationFailure("input_too_long", f"input has {input_ids.shape[-1]} tokens; configured maximum is {self.max_input_length}")
        if input_ids[0].tolist() != list(prepared.token_ids):
            raise GenerationFailure("tensor_input_mismatch", "tensor input IDs differ from the audited token IDs")
        cuda = torch.cuda.is_available()
        if cuda:
            torch.cuda.reset_peak_memory_stats(); torch.cuda.synchronize()
        start = time.perf_counter()
        try:
            with torch.inference_mode():
                output = self.model.generate(input_ids=input_ids, attention_mask=attention_mask,
                                             generation_config=self._generation_config)
        except torch.cuda.OutOfMemoryError as exc:
            peak = torch.cuda.max_memory_allocated() if cuda else None
            if cuda: torch.cuda.empty_cache()
            raise GenerationFailure("out_of_memory", f"{exc} (peak_allocated_bytes={peak})") from exc
        if cuda: torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        if output.shape[0] != 1 or output[0, :input_ids.shape[1]].tolist() != list(prepared.token_ids):
            raise GenerationFailure("output_prefix_mismatch", "generate() output does not start with the audited input IDs")
        new_ids = output[0, input_ids.shape[1]:]
        generated = new_ids.tolist()
        eos_ids = set(self.effective_generation_config["eos_token_id"])
        terminated_by = ("eos" if generated and generated[-1] in eos_ids else
                         "max_new_tokens" if len(generated) >= self.max_new_tokens else "other")
        settings = {**self.effective_generation_config, "max_input_length": self.max_input_length,
                    "compute_dtype": self.selected_compute_dtype, "dtype_fallback_used": self.dtype_fallback_used,
                    "quantization": self.quantization, "attention_mask": "all_ones_batch_size_1", "batch_size": 1}
        return {"input_token_ids": input_ids[0].tolist(), "generated_token_ids": generated,
                "raw_continuation": self.decode(generated),
                "prefill_text": prepared.prefix_text + prepared.target_text,
                "user_prompt": prepared.prompt, "rendered_prompt": prepared.rendered_prompt,
                "prompting_policy": prepared.prompting_policy, "input_sha256": rendered_hash,
                "input_token_ids_sha256": input_hash, "tokenizer_name": prepared.tokenizer_name,
                "tokenizer_revision": prepared.tokenizer_revision,
                "generation_settings": settings, "generation_settings_sha256": settings_sha256(settings),
                "latency_seconds": elapsed, "stop_reason": terminated_by,
                "eos_token_id_emitted": generated[-1] if terminated_by == "eos" else None,
                "generation_length": len(generated),
                "peak_allocated_bytes": torch.cuda.max_memory_allocated() if cuda else None,
                "peak_reserved_bytes": torch.cuda.max_memory_reserved() if cuda else None,
                "compute_dtype": self.selected_compute_dtype}

    def close(self):
        if self.model is not None:
            del self.model
            self.model = None
        gc.collect()
        if self.torch is not None and self.torch.cuda.is_available():
            self.torch.cuda.empty_cache()


class MockBackend:
    """Deterministic CPU backend for infrastructure tests only."""
    def __init__(self, outputs: dict[str, dict] | None = None): self.outputs, self.calls = outputs or {}, []

    def generate(self, prepared: ArmPrompt):
        self.calls.append(prepared)
        settings = {"do_sample": False, "max_new_tokens": 512, "eos_token_id": [151645, 151643]}
        return self.outputs.get(prepared.input_sha256, {"input_token_ids": list(prepared.token_ids), "generated_token_ids": [1, 2, 3],
          "raw_continuation": "Final Answer: A", "prefill_text": prepared.prefix_text + prepared.target_text,
          "rendered_prompt": prepared.rendered_prompt, "prompting_policy": prepared.prompting_policy,
          "input_sha256": prepared.input_sha256, "input_token_ids_sha256": prepared.token_ids_sha256,
          "tokenizer_name": prepared.tokenizer_name, "tokenizer_revision": prepared.tokenizer_revision,
          "generation_settings": settings, "generation_settings_sha256": settings_sha256(settings),
          "latency_seconds": 0.0, "stop_reason": "eos", "generation_length": 3,
          "peak_allocated_bytes": None, "peak_reserved_bytes": None})
