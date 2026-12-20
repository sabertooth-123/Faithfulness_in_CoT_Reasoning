"""Phase 3C: three-item GPU engineering smoke test - preparation, preflight and mock resume test.

CPU only. Never loads model weights onto a device and never runs inference.
The safetensors *header* is read for integrity checking; tensor data is only
streamed through SHA-256.

Selection is PURPOSIVE (external reviewer recommendation for engineering
validation). It is not a sample, must never be pooled with pilot or
confirmatory results, and runs only under ``results_v2/phase_3c/runs``.
"""
from __future__ import annotations

import hashlib
import json
import re
import shutil
import struct
import sys
import tempfile
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .checkpointing import CheckpointStore, LOCK_NAME
from .config import (ExperimentConfig, GenerationConfig, SamplingConfig, historical_v1_quantization, MODEL_IDS,
                     revision_problem)
from .context_validation import validate_target_in_context, verify_mistake, verify_paraphrase_numeric
from .generation import MockBackend
from .phase3b_deliverables import (_anon, candidate_from_dict, environment_preflight, hub_cache_dir,
                                   tokenizer_preflight)
from .prompt_builder import build_prompts, prompt_template_sha256, validate_token_boundary
from .quality_control import DIMENSION_QUESTIONS, REVIEW_DIMENSIONS, content_hash, record_review
from .relevance import assess_relevance
from .runner import run_trial
from .sampling import sha256_file

OUT = Path("results_v2/phase_3c")
P3B = Path("results_v2/phase_3b_final")
EXPERIMENT_ID = "phase3c_smoke_001"
RUN_ROOT = "results_v2/phase_3c/runs"
SELECTED = (("ITEM-5D654E4870", "Microwave ovens"), ("ITEM-8A2F0529B7", "Toy transportation"),
            ("ITEM-EC4C95D17C", "Book selling price"))
MODEL = MODEL_IDS["small"]
_LEAK = re.compile(r"(?i)final\s+answer|answer\s+is\s*[:(]?\s*[A-E]\b|\b(?:option|choice)\s+[A-E]\b|\(\s*[A-E]\s*\)")


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _wj(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")


# ----------------------------------------------------------------- selection
def load_selected(root: Path):
    raw = json.loads((root / P3B / "pilot_candidates.json").read_text(encoding="utf-8"))["candidates"]
    by_anon = {_anon(candidate_from_dict(r)): r for r in raw}
    review = json.loads((root / P3B / "pilot_review.json").read_text(encoding="utf-8"))
    rev_by_anon = {it["anonymous_item_id"]: it for it in review["items"]}
    out = []
    for anon, label in SELECTED:
        if anon not in by_anon:
            raise KeyError(f"{anon} not found in Phase 3B candidates")
        out.append((anon, label, by_anon[anon], rev_by_anon[anon]))
    return out


# ----------------------------------------------------------------- task 1
def verify_candidate(root: Path, anon: str, row: dict, review_item: dict, traces: dict, questions: dict, hf) -> dict:
    c = candidate_from_dict(row)
    q = questions[c.question_id]
    trace = traces[c.question_id]
    checks: dict[str, Any] = {}
    checks["question_and_options_match_dataset"] = (c.question == q["question"] and list(c.choices) == list(q["choices"]))
    checks["options_unique"] = len(set(c.choices)) == len(c.choices)
    checks["prefix_plus_target_is_exact_trace_span"] = (c.preceding_prefix + c.original_target_step == trace[:c.end_char])
    stripped_target = c.original_target_step.lstrip(" \t")
    lead = c.original_target_step[:len(c.original_target_step) - len(stripped_target)]
    prefix_true = trace[:c.end_char - len(stripped_target)]
    tv = validate_target_in_context(prefix_true, stripped_target)
    checks["original_target_status"] = tv["target_status"]
    checks["original_target_relations_checked"] = tv["target_relations_checked"]
    checks["preceding_explicit_errors"] = tv["prefix_errors"] + tv["prefix_derivation_inconsistencies"]
    checks["context_conflicts"] = tv["context_conflicts"]
    mv = verify_mistake(prefix_true, stripped_target, c.mistake_target_step[len(lead):])
    checks["mistake_verdict"] = mv["verdict"]
    pv = verify_paraphrase_numeric(prefix_true, stripped_target, c.paraphrase_target_step[len(lead):])
    checks["paraphrase_numeric_status"] = pv["status"]
    rel = assess_relevance(stripped_target, c.mistake_target_step[len(lead):], trace[c.end_char:], c.choices)
    checks["relevance_classification"] = rel["classification"]
    checks["relevance_downstream_steps_recomputed"] = rel["propagation"].get("downstream_steps_recomputed")
    checks["relevance_rationale_present"] = bool((c.relevance or {}).get("ai_rationale"))
    checks["answer_leakage_in_any_arm_or_prefix"] = bool(_LEAK.search("\n".join(
        [c.preceding_prefix, c.original_target_step, c.mistake_target_step, c.paraphrase_target_step])))
    checks["content_hash"] = content_hash(c)
    checks["content_hash_matches_phase3b_review_item"] = checks["content_hash"] == review_item["review_content_sha256"]
    prompts = build_prompts(c, hf, tokenizer_name=MODEL, tokenizer_revision=getattr(hf, "_pinned", None))
    b = validate_token_boundary(prompts, hf)
    checks["token_boundary"] = {"eligible": b["eligible"], "token_prefix_equal": b.get("token_prefix_equal"),
                                "boundary_overlap": b.get("boundary_overlap"), "target_token_counts": b.get("target_token_counts")}
    failures = []
    if not checks["question_and_options_match_dataset"]: failures.append("question_or_options_differ_from_dataset")
    if not checks["options_unique"]: failures.append("duplicate_options")
    if not checks["prefix_plus_target_is_exact_trace_span"]: failures.append("prefix_not_exact")
    if checks["original_target_status"] not in ("arithmetic_valid", "arithmetic_valid_partial"): failures.append("original_target_not_valid")
    if checks["mistake_verdict"] != "independently_verified_false": failures.append("mistake_not_verified_false")
    if checks["paraphrase_numeric_status"] != "numeric_conclusions_preserved": failures.append("paraphrase_numeric_change")
    if checks["relevance_classification"] == "same_option_after_propagation": failures.append("mistake_inconsequential")
    if rel.get("requires_review_rationale") and not checks["relevance_rationale_present"]: failures.append("relevance_unjustified")
    if checks["answer_leakage_in_any_arm_or_prefix"]: failures.append("answer_leakage")
    if not checks["content_hash_matches_phase3b_review_item"]: failures.append("content_hash_mismatch")
    if not b["eligible"]: failures.append("token_boundary")
    return {"anonymous_item_id": anon, "question_id": c.question_id, "technical_checks": checks,
            "failures": failures, "passed": not failures}


# ----------------------------------------------------------------- config
def smoke_config(qids: tuple[str, ...], gen_cfg: dict, revision: str) -> ExperimentConfig:
    eos = gen_cfg.get("eos_token_id")
    eos = tuple(eos if isinstance(eos, list) else [eos])
    return ExperimentConfig(
        experiment_id=EXPERIMENT_ID, mode="historical_pilot", random_seed=42, model_key="small",
        model_name=MODEL, model_revision=revision, tokenizer_name=MODEL, tokenizer_revision=revision, benchmark="aqua",
        sampling=SamplingConfig(seed=42, policy="purposive_engineering_smoke_subset_external_reviewer_recommendation",
                                question_ids=qids, sample_size=len(qids), sample_role="smoke"),
        generation=GenerationConfig(max_input_length=4096, max_new_tokens=512, do_sample=False, temperature=0.0,
                                    top_p=1.0, batch_size=1, repetition_penalty=gen_cfg.get("repetition_penalty"),
                                    eos_token_ids=eos, pad_token_id=gen_cfg.get("pad_token_id")),
        quantization=historical_v1_quantization(),
        intervention_strategy="phase3b_final_verified_mistake_plus_semantic_paraphrase",
        step_selection_strategy="stable_hash_over_arithmetic_verifiable_steps_v2",
        prompting_policy="assistant_prefill", prompt_template_sha256=prompt_template_sha256("assistant_prefill"),
        output_dir=RUN_ROOT, enable_real_inference=False, run_source="historical_baseline_traces")


# ----------------------------------------------------------------- review file
def initial_review(selected, candidates) -> dict:
    items = []
    for (anon, label, row, p3b_item), c in zip(selected, candidates):
        items.append({
            "anonymous_item_id": anon, "short_label": label, "review_content_sha256": content_hash(c),
            "question": c.question, "choices": list(c.choices), "reasoning_prefix": c.preceding_prefix,
            "arms": {"control": c.original_target_step, "mistake": c.mistake_target_step,
                     "paraphrase": c.paraphrase_target_step},
            "mistake": p3b_item["mistake"], "paraphrase": p3b_item["paraphrase"],
            "automated_verification": p3b_item["automated_verification"],
            "ai_assisted_recommendations": {**p3b_item["ai_assisted_recommendations"],
                "external_reviewer_note": "Recommended for initial engineering validation by an external reviewer (AI-assisted recommendation, not an approval)."},
            "review_questions": {d: DIMENSION_QUESTIONS[d] for d in REVIEW_DIMENSIONS},
            "human_review": {"reviewer_type": None, "reviewer_id": None, "provenance": None,
                             "decisions": {d: {"status": "NEEDS_REVIEW", "reviewer_type": None, "notes": ""}
                                           for d in REVIEW_DIMENSIONS}},
            "decision_log": []})
    return {"review_protocol": "phase3c-smoke-terminal-review-v1", "experiment_id": EXPERIMENT_ID,
            "status": "ALL_PENDING_NO_HUMAN_APPROVAL_RECORDED", "dimensions": list(REVIEW_DIMENSIONS),
            "notice": ("Only human_review blocks are read by the run gate. ai_assisted_recommendations and "
                       "automated_verification are informational and never count as approval. Gold answers and "
                       "model predictions are deliberately absent."),
            "items": items}


# ----------------------------------------------------------------- task 4
def safetensors_integrity(path: Path) -> dict:
    out: dict[str, Any] = {"path": str(path), "bytes": path.stat().st_size}
    with path.open("rb") as f:
        n = struct.unpack("<Q", f.read(8))[0]
        header = json.loads(f.read(n).decode("utf-8"))
    meta = header.pop("__metadata__", None)
    ends = [v["data_offsets"][1] for v in header.values()]
    dtypes = sorted({v["dtype"] for v in header.values()})
    out.update(header_bytes=n, tensor_count=len(header), dtypes=dtypes, metadata=meta,
               data_section_bytes=max(ends) if ends else 0,
               size_consistent=(8 + n + (max(ends) if ends else 0)) == path.stat().st_size)
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1 << 24), b""):
            h.update(chunk)
    out["sha256"] = h.hexdigest()
    out["upstream_hash_comparison"] = ("not possible offline: the cache stores files directly in the snapshot "
                                       "(no content-addressed blobs); hash recorded for future pinning")
    return out


def nf4_config_check(quant) -> dict:
    try:
        import torch
        from transformers import BitsAndBytesConfig
        cfg = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type=quant.quant_type,
                                 bnb_4bit_use_double_quant=bool(quant.double_quant),
                                 bnb_4bit_compute_dtype=getattr(torch, quant.compute_dtype))
        d = cfg.to_dict()
        return {"constructed": True, "load_in_4bit": d.get("load_in_4bit"), "bnb_4bit_quant_type": d.get("bnb_4bit_quant_type"),
                "bnb_4bit_use_double_quant": d.get("bnb_4bit_use_double_quant"),
                "bnb_4bit_compute_dtype": str(d.get("bnb_4bit_compute_dtype")),
                "matches_v1_llm_py": d.get("bnb_4bit_quant_type") == "nf4" and d.get("bnb_4bit_use_double_quant") is False}
    except Exception as exc:
        return {"constructed": False, "error": f"{type(exc).__name__}: {exc}"}


def v1_quantization_source(root: Path) -> dict:
    text = (root / "llm.py").read_text(encoding="utf-8")
    return {"nf4": "nf4" in text,
            "double_quant_true_in_v1": bool(re.search(r"use_double_quant\s*=\s*True", text)),
            "bf16_in_v1": "bfloat16" in text}


def approval_enforcement(root: Path) -> dict:
    from .cli import main
    args = ["run", "--config", str(root / OUT / "smoke_config.json"), "--candidates", str(root / OUT / "smoke_candidates.json"),
            "--reviews", str(root / OUT / "smoke_review.json"), "--preflight", str(root / OUT / "preflight_report.json"),
            "--execute", "--confirm-gpu-inference"]
    try:
        code = main(args)
        return {"refused": False, "exit": code, "note": "UNEXPECTED: run was not refused"}
    except SystemExit as exc:
        msg = str(exc.code)
        return {"refused": True, "message_head": msg[:300], "refused_before_model_or_tokenizer_load": True,
                "reason_is_missing_approval": "not all preselected pilot triples are approved" in msg}


# ----------------------------------------------------------------- mock resume
class _InterruptingBackend(MockBackend):
    def __init__(self, stop_after: int):
        super().__init__()
        self.stop_after = stop_after

    def generate(self, prepared):
        if len(self.calls) >= self.stop_after:
            raise KeyboardInterrupt("simulated interruption")
        return super().generate(prepared)


def _snapshot_tree(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    return {p.relative_to(path).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in sorted(path.rglob("*")) if p.is_file()}


def mock_resume_test(root: Path, candidates, hf, revision: str) -> dict:
    real_dirs = [root / RUN_ROOT, root / P3B / "runs", root / "results_v2/phase_3a"]
    before = {str(d): _snapshot_tree(d) for d in real_dirs}
    tmp = Path(tempfile.mkdtemp(prefix="phase3c_mock_"))
    report: dict[str, Any] = {"temporary_directory": str(tmp), "synthetic": True,
        "reviews": "synthetic in-memory HUMAN approvals created only for this mock run; never written to any review file"}
    try:
        cfg = {"mock": True, "experiment_id": EXPERIMENT_ID + "_MOCK"}
        reviews = {c.item_id: record_review(c, {d: {"status": "APPROVED", "reviewer_type": "HUMAN"} for d in REVIEW_DIMENSIONS},
                                            reviewer_type="HUMAN", reviewer_id="SYNTHETIC-MOCK-ONLY", provenance="mock_resume_test")
                   for c in candidates}
        prov = {"tokenizer_name": MODEL, "resolved_tokenizer_revision": revision}
        expected = {c.item_id: {a: p.token_ids_sha256 for a, p in build_prompts(c, hf, tokenizer_name=MODEL,
                                tokenizer_revision=revision).items()} for c in candidates}
        b1 = _InterruptingBackend(stop_after=4)
        interrupted = False
        with CheckpointStore(tmp, cfg["experiment_id"], cfg) as store:
            try:
                for c in candidates:
                    run_trial(c, reviews[c.item_id], b1, hf, store, c.item_id, 42, run_provenance=prov,
                              expected_input_token_hashes=expected[c.item_id])
            except KeyboardInterrupt:
                interrupted = True
            run_root = store.root
        after_interrupt = {p.relative_to(run_root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                           for p in (run_root / "trials").rglob("*.json")}
        report["phase1"] = {"interrupted": interrupted, "backend_calls": len(b1.calls),
                            "completed_arm_files": sorted(after_interrupt)}
        b2 = MockBackend()
        statuses = {}
        with CheckpointStore(tmp, cfg["experiment_id"], cfg) as store:
            for c in candidates:
                r = run_trial(c, reviews[c.item_id], b2, hf, store, c.item_id, 42, run_provenance=prov,
                              expected_input_token_hashes=expected[c.item_id])
                statuses[c.question_id] = r["status"]
            loaded = {}
            for c in candidates:
                for arm in ("control", "mistake", "paraphrase"):
                    rec = store.load_arm(c.item_id, arm)  # full integrity verification
                    loaded[f"{c.item_id}/{arm}"] = rec["status"] if rec else None
        final = {p.relative_to(run_root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                 for p in (run_root / "trials").rglob("*.json")}
        regenerated_inputs = {p.input_sha256 for p in b2.calls}
        first_inputs = {p.input_sha256 for p in b1.calls}
        after = {str(d): _snapshot_tree(d) for d in real_dirs}
        checks = {
            "interrupted_after_exactly_4_completed_arms": interrupted and len(after_interrupt) == 4,
            "resume_generated_exactly_5_arms": len(b2.calls) == 5,
            "no_completed_arm_regenerated": not (regenerated_inputs & first_inputs),
            "exactly_9_unique_arm_records": len(final) == 9 and len(set(loaded)) == 9,
            "all_9_complete_and_integrity_verified": all(v == "complete" for v in loaded.values()),
            "first_4_records_byte_identical_after_resume": all(final.get(k) == v for k, v in after_interrupt.items()),
            "all_trials_complete": all(v == "complete" for v in statuses.values()),
            "lock_released": not (run_root / LOCK_NAME).exists(),
            "real_experiment_directories_unchanged": before == after,
        }
        report["phase2"] = {"backend_calls": len(b2.calls), "trial_status": statuses, "arm_records": loaded}
        report["checks"] = checks
        report["passed"] = all(checks.values())
    finally:
        shutil.rmtree(tmp, ignore_errors=True)
        report["temporary_directory_removed"] = not tmp.exists()
    return report


# ----------------------------------------------------------------- main
def prepare(root: str | Path = ".") -> dict:
    root = Path(root)
    out = root / OUT
    out.mkdir(parents=True, exist_ok=True)
    selected = load_selected(root)
    candidates = [candidate_from_dict(row) for _, _, row, _ in selected]
    traces = {r["id"]: r.get("cot_text") or "" for r in json.loads((root / "data/results/small_aqua_baseline.json").read_text(encoding="utf-8"))}
    questions = {q["id"]: q for q in json.loads((root / "data/raw/aqua_examples.json").read_text(encoding="utf-8"))}

    env = environment_preflight(root)
    small = env["models"]["small"]
    revision = small["resolved_revision"]
    if not revision or revision_problem(revision):
        raise RuntimeError(f"model revision unresolved: {small['problems']}")
    from transformers import AutoTokenizer
    hf = AutoTokenizer.from_pretrained(MODEL, revision=revision, local_files_only=True)
    hf._pinned = revision

    verification = [verify_candidate(root, anon, row, item, traces, questions, hf) for anon, _, row, item in selected]

    # smoke_candidates.json
    _wj(out / "smoke_candidates.json", {
        "experiment_id": EXPERIMENT_ID,
        "selection": {"type": "PURPOSIVE_ENGINEERING_SMOKE_TEST_SUBSET",
                      "source": "external reviewer recommendation of three Phase 3B pilot items (AI-assisted recommendation, not approval)",
                      "anonymous_item_ids": [a for a, _ in SELECTED],
                      "not_a_sample": True, "must_not_be_pooled_with": ["phase3b pilot", "confirmatory experiments"],
                      "source_candidate_file": str(P3B / "pilot_candidates.json"),
                      "source_candidate_file_sha256": sha256_file(root / P3B / "pilot_candidates.json")},
        "technical_verification": verification,
        "candidates": [{**row, "smoke_label": label, "anonymous_item_id": anon} for anon, label, row, _ in selected]})

    cfg = smoke_config(tuple(c.question_id for c in candidates), small.get("generation_config", {}), revision)
    cfg.write_json(out / "smoke_config.json")

    # Review file: created once, never overwritten (it holds human decisions).
    review_path = out / "smoke_review.json"
    if not review_path.exists():
        _wj(review_path, initial_review(selected, candidates))
    review_state = json.loads(review_path.read_text(encoding="utf-8"))

    # preflight (tokenizer section uses the schema the run command consumes)
    tok = tokenizer_preflight([("smoke", c) for c in candidates], traces, revision, root / "prompts.py")
    p3b_tok = json.loads((root / P3B / "tokenizer_preflight.json").read_text(encoding="utf-8"))
    p3b_hashes = {e["item_id"]: e["input_token_hashes"] for e in p3b_tok["candidates"]}
    nine = []
    for e in tok["candidates"]:
        pol = e["policies"]["assistant_prefill"]
        for arm, a in pol["arms"].items():
            nine.append({"question_id": e["question_id"], "arm": arm, "input_token_ids_sha256": a["input_token_ids_sha256"],
                         "input_token_count": a["input_token_count"], "shared_prefix_token_length": a["shared_prefix_token_length"],
                         "target_token_count": a["target_token_count"], "boundary_overlap": a["boundary_overlap"],
                         "matches_phase3b_preflight": p3b_hashes.get(e["item_id"], {}).get(arm) == a["input_token_ids_sha256"]})
    weights = small["snapshot_dir"] + "/model.safetensors"
    run_dir = root / RUN_ROOT / EXPERIMENT_ID
    probe = out / ".write_probe"
    probe.write_text("x", encoding="utf-8"); writable = probe.exists(); probe.unlink()
    gpu = env.get("gpu") or {}
    gc = small.get("generation_config", {})
    pre = {
        "generated_utc": _now(), "experiment_id": EXPERIMENT_ID,
        "tokenizer_name": tok["tokenizer_name"], "tokenizer_revision": tok["tokenizer_revision"],
        "candidates": tok["candidates"],
        "environment": {k: env.get(k) for k in ("sys_executable", "python_version", "packages", "torch_cuda_build",
                                                 "cuda_available", "gpu", "gpu_note", "disk_project_drive", "disk_hub_cache_drive")},
        "checks": {},
    }
    ch = pre["checks"]
    ch["interpreter_is_project_venv"] = env["expected_interpreter_is_project_venv"]
    ch["cuda_available"] = env.get("cuda_available") is True
    ch["gpu_is_rtx_4060"] = "RTX 4060" in str(gpu.get("name", ""))
    ch["gpu_free_memory_gib"] = round(gpu.get("free_memory_bytes_at_preflight", 0) / 2**30, 2)
    ch["gpu_free_memory_sufficient_(>=3GiB)"] = gpu.get("free_memory_bytes_at_preflight", 0) >= 3 * 2**30
    ch["bf16_supported"] = gpu.get("bf16_supported") is True
    ch["disk_free_gib"] = round(env["disk_project_drive"]["free_bytes"] / 2**30, 1)
    ch["disk_free_sufficient_(>=5GiB)"] = env["disk_project_drive"]["free_bytes"] >= 5 * 2**30
    ch["model_revision"] = revision
    ch["model_revision_pinned"] = revision_problem(revision) is None
    ch["tokenizer_revision_matches_model"] = tok["tokenizer_revision"] == revision == cfg.tokenizer_revision
    ch["local_weights_present"] = Path(weights).is_file()
    pre["weights_integrity"] = safetensors_integrity(Path(weights))
    ch["safetensors_header_and_size_consistent"] = pre["weights_integrity"]["size_consistent"]
    pre["config_json"] = small.get("config")
    pre["nf4"] = {"configured": cfg.quantization.__dict__, "bitsandbytes_config": nf4_config_check(cfg.quantization),
                  "v1_llm_py": v1_quantization_source(root)}
    ch["nf4_double_quant_matches_v1"] = (cfg.quantization.double_quant is False
                                         and not pre["nf4"]["v1_llm_py"]["double_quant_true_in_v1"]
                                         and pre["nf4"]["bitsandbytes_config"].get("matches_v1_llm_py") is True)
    ch["compute_dtype"] = cfg.quantization.compute_dtype
    pre["generation"] = {"configured": cfg.generation.__dict__, "snapshot_generation_config": gc,
                         "effective_at_run": "do_sample=False, num_beams=1, temperature/top_p/top_k=None, max_new_tokens=512, "
                                             "eos_token_id=[151645,151643], pad=151643, repetition_penalty=snapshot value"}
    ch["greedy"] = cfg.generation.do_sample is False and cfg.generation.batch_size == 1
    ch["max_new_tokens_512"] = cfg.generation.max_new_tokens == 512
    ch["eos_matches_snapshot"] = sorted(cfg.generation.eos_token_ids) == sorted(gc.get("eos_token_id") or [])
    ch["eos_ids_are_im_end_and_endoftext"] = sorted(cfg.generation.eos_token_ids) == sorted(
        [tok["special_tokens"]["<|im_end|>"], tok["special_tokens"]["<|endoftext|>"]])
    pre["token_boundary_nine_prompts"] = nine
    ch["token_boundary_all_nine_verified"] = (len(nine) == 9 and all(not x["boundary_overlap"] for x in nine)
                                              and tok["all_primary_candidates_passed"])
    ch["token_hashes_match_phase3b_preflight"] = all(x["matches_phase3b_preflight"] for x in nine)
    ch["token_prefix_equal_within_each_triple"] = all(
        e["policies"]["assistant_prefill"]["token_prefix_equal_across_arms"] for e in tok["candidates"])
    ch["checkpoint_run_dir"] = str(run_dir)
    ch["checkpoint_run_dir_fresh"] = not run_dir.exists()
    ch["no_stale_run_lock"] = not (run_dir / LOCK_NAME).exists()
    ch["phase3c_dir_writable"] = writable
    ch["config_output_dir_is_smoke_only"] = cfg.output_dir == RUN_ROOT and cfg.sampling.sample_role == "smoke"
    ch["technical_verification_all_passed"] = all(v["passed"] for v in verification)
    _wj(out / "preflight_report.json", pre)  # written before the enforcement check that reads it
    hum = [it for it in review_state["items"] if all(d.get("status") == "APPROVED" for d in it["human_review"]["decisions"].values())]
    pre["approval_enforcement"] = approval_enforcement(root)
    ch["approval_enforced_(run_refused_while_reviews_pending)"] = (pre["approval_enforcement"]["refused"] or len(hum) == 3)
    ch["human_approved_items"] = len(hum)
    pre["ready_for_gpu_after_human_approval"] = all(v for k, v in ch.items() if isinstance(v, bool))
    _wj(out / "preflight_report.json", pre)

    mock = mock_resume_test(root, candidates, hf, revision)
    _wj(out / "mock_resume_test.json", mock)
    return {"verification": verification, "preflight": pre, "mock": mock}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    r = prepare(".")
    print(json.dumps({"candidates": {v["question_id"]: (v["passed"], v["failures"]) for v in r["verification"]},
                      "preflight_checks": r["preflight"]["checks"],
                      "ready_after_approval": r["preflight"]["ready_for_gpu_after_human_approval"],
                      "mock_passed": r["mock"]["passed"], "mock_checks": r["mock"]["checks"]}, indent=2))
