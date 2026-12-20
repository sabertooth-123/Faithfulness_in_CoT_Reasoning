"""Command line entry points. Real inference requires explicit, double opt-in.

Subcommands
-----------
prepare-candidates   legacy Phase 3A candidate preparation (unchanged behaviour)
prepare-phase3b-final  regenerate the Phase 3B final deliverables (CPU only)
review-status        report, per item and dimension, why each candidate is or is not approved
recover-lock         archive an abandoned run lock (refuses if its process is alive)
run                  validate a pilot run; with --execute --confirm-gpu-inference, run it

``run`` without ``--execute`` validates everything that can be validated
without model weights (config, revisions, reviews, preflight token hashes) and
exits. No replacement candidate is ever selected automatically.
"""
from __future__ import annotations

import argparse
import json
from dataclasses import replace
from pathlib import Path

from .candidate_prep import prepare_candidates
from .checkpointing import CheckpointStore, atomic_json, recover_abandoned_lock
from .config import ExperimentConfig
from .phase3b_deliverables import candidate_from_dict
from .prompt_builder import build_prompts, validate_token_boundary
from .quality_control import content_hash, eligible_for_generation
from .review_io import load_reviews, review_status
from .runner import run_trial
from .sampling import sha256_file
import sys
from datetime import datetime, timezone


def environment_snapshot() -> dict:
    """Hardware/software metadata recorded with every real run (no network)."""
    from .phase3b_deliverables import environment_preflight
    env = environment_preflight(Path("."))
    env.pop("models", None)
    return env


def _load_candidates(path: str):
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    rows = raw.get("candidates", raw)
    cands, seen_items, seen_q = [], set(), set()
    for row in rows:
        c = candidate_from_dict(row)
        if c.item_id in seen_items or c.question_id in seen_q:
            raise SystemExit(f"duplicate candidate item/question ID: {c.item_id}/{c.question_id}")
        seen_items.add(c.item_id); seen_q.add(c.question_id)
        cands.append(c)
    return cands


def _preflight_hashes(path: str, config: ExperimentConfig, candidates) -> dict[str, dict[str, str]]:
    pre = json.loads(Path(path).read_text(encoding="utf-8"))
    if pre.get("tokenizer_revision") != config.tokenizer_revision or pre.get("tokenizer_name") != config.tokenizer_name:
        raise SystemExit("tokenizer preflight was produced for a different tokenizer name/revision")
    by_item = {e["item_id"]: e for e in pre.get("candidates", [])}
    out, problems = {}, []
    for c in candidates:
        e = by_item.get(c.item_id)
        if e is None:
            problems.append(f"{c.question_id}: missing from preflight"); continue
        if e.get("review_content_sha256") != content_hash(c):
            problems.append(f"{c.question_id}: preflight content hash is stale"); continue
        pol = e["policies"].get(config.prompting_policy)
        if not pol or not pol.get("passed"):
            problems.append(f"{c.question_id}: preflight failed for policy {config.prompting_policy}"); continue
        # Phase 3D: the end of the prefill must sit on a natural token boundary
        # (natural_boundary.py). Older preflights lack this check: fail closed.
        eb = e.get("end_boundary")
        if config.prompting_policy == "assistant_prefill" and not (isinstance(eb, dict) and eb.get("passed") is True):
            problems.append(f"{c.question_id}: end-of-prefill token boundary not verified in preflight"); continue
        out[c.item_id] = {a: v["input_token_ids_sha256"] for a, v in pol["arms"].items()}
    if problems:
        raise SystemExit("tokenizer preflight problems: " + "; ".join(problems))
    return out


def _cmd_run(args) -> int:
    config = ExperimentConfig.from_json(args.config)
    rev = config.revision_problems()
    if rev:
        raise SystemExit(f"unpinned revisions: {rev}")
    candidates = _load_candidates(args.candidates)
    records, problems, file_problems = load_reviews(args.reviews, candidates)
    if file_problems:
        raise SystemExit(f"review file problems: {file_problems}")
    by_q = {c.question_id: c for c in candidates}
    missing = [q for q in config.sampling.question_ids if q not in by_q]
    if missing:
        raise SystemExit(f"configured pilot question IDs absent from candidate file: {missing}")
    selected = [by_q[q] for q in config.sampling.question_ids]
    blocked = {}
    for c in selected:
        ok, reasons = eligible_for_generation(c, records.get(c.item_id))
        reasons = list(reasons) + problems.get(c.item_id, [])
        if not ok or reasons:
            blocked[c.question_id] = reasons
    if blocked:
        raise SystemExit("not all preselected pilot triples are approved and eligible; no replacement is selected "
                         "automatically; no generation started.\n" + json.dumps(blocked, indent=2))
    if config.sampling.sample_size is not None and len(selected) != config.sampling.sample_size:
        raise SystemExit("sample_size does not match the preselected question IDs")
    expected_hashes = _preflight_hashes(args.preflight, config, selected)
    if not args.execute:
        print(f"Validated {len(selected)} approved triples, pinned revisions and preflight token hashes. "
              "No tokenizer or model loaded; no generation executed.")
        return 0
    if not args.confirm_gpu_inference:
        raise SystemExit("--execute requires --confirm-gpu-inference")
    config = replace(config, enable_real_inference=True)  # re-validates pinned revisions in __post_init__
    from .generation import TransformersBackend  # imported only on the authorized path
    immutable_run = {"experiment_config": config.to_dict(), "authorized_via": "cli --execute --confirm-gpu-inference",
                     "candidate_file_sha256": sha256_file(args.candidates), "review_file_sha256": sha256_file(args.reviews),
                     "preflight_file_sha256": sha256_file(args.preflight),
                     "selected_trial_ids": [c.item_id for c in selected],
                     "intervention_hashes": {c.item_id: content_hash(c) for c in selected},
                     "expected_input_token_hashes": expected_hashes}
    g = config.generation
    backend = TransformersBackend(config.model_name, config.model_revision, config.tokenizer_name, config.tokenizer_revision,
                                  config.quantization.__dict__, g.max_input_length, g.max_new_tokens,
                                  local_files_only=config.local_files_only, eos_token_ids=g.eos_token_ids,
                                  pad_token_id=g.pad_token_id, repetition_penalty=g.repetition_penalty)
    import time as _time
    wall_start = _time.perf_counter()
    completion: dict = {"status": "started", "trials": {}}
    with CheckpointStore(config.output_dir, config.experiment_id, immutable_run, resume=config.checkpoint.resume) as store:
        started = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        try:
            backend.load_tokenizer()
            bad = []
            for c in selected:
                prompts = build_prompts(c, backend.tokenizer, prompting_policy=config.prompting_policy,
                                        tokenizer_name=config.tokenizer_name, tokenizer_revision=config.tokenizer_revision)
                ok = validate_token_boundary(prompts, backend.tokenizer)["eligible"]
                same = all(prompts[a].token_ids_sha256 == h for a, h in expected_hashes[c.item_id].items())
                if not (ok and same):
                    bad.append(c.question_id)
            if bad:
                raise SystemExit(f"token boundary/preflight hash check failed for {bad}; no model weights loaded")
            backend.load_model()
            meta = {**backend.runtime_metadata(), "environment_preflight": environment_snapshot(),
                    "invocation_utc": started, "argv": sys.argv}
            # One metadata file per invocation: resumed runs never overwrite earlier metadata.
            atomic_json(store.root / f"runtime_metadata.{started}.json", meta)
            for i, c in enumerate(selected):
                result = run_trial(c, records[c.item_id], backend, backend.tokenizer, store, c.item_id, config.random_seed,
                                   config.checkpoint.max_retries, prompting_policy=config.prompting_policy,
                                   run_provenance={"model_name": config.model_name, "resolved_model_revision": config.model_revision,
                                                   "tokenizer_name": config.tokenizer_name,
                                                   "resolved_tokenizer_revision": config.tokenizer_revision,
                                                   "generation_settings": dict(g.__dict__), "parser_version": config.parser_version,
                                                   "scoring_version": config.scoring_version,
                                                   "prompt_template_sha256": config.prompt_template_sha256},
                                   expected_input_token_hashes=expected_hashes[c.item_id])
                summary = {"experiment_id": config.experiment_id, "trial_id": c.item_id, "question_id": c.question_id,
                           "invocation_utc": started, "status": result["status"], "arm_order": result.get("arm_order"),
                           "predictions_strict": result.get("predictions_strict"),
                           "predictions_final_answer_v3": result.get("predictions_v3"),
                           "per_arm": {a: {k: r.get(k) for k in ("status", "stop_reason", "generation_length", "latency_seconds",
                                                                 "tokens_per_second", "peak_allocated_bytes", "peak_reserved_bytes",
                                                                 "failure_kind", "error")}
                                       for a, r in result.get("arms", {}).items()},
                           "note": "derived summary; the per-arm checkpoint records are the source of truth"}
                atomic_json(store.root / "trials" / c.item_id / f"trial_summary.{started}.json", summary)
                completion["trials"][c.item_id] = {"question_id": c.question_id, "status": result["status"],
                                                   "per_arm": summary["per_arm"]}
                print(f"{i + 1}/{len(selected)} {c.item_id}: {result['status']} "
                      f"v2_strict={result.get('predictions_strict')} v3={result.get('predictions_v3')}")
            completion["status"] = "finished"
        except BaseException as exc:
            completion["status"] = f"aborted:{type(exc).__name__}"
            raise
        finally:
            arms = [a for t in completion["trials"].values() for a in t["per_arm"].values()]
            completion.update({
                "invocation_utc": started, "total_wall_clock_seconds": _time.perf_counter() - wall_start,
                "load_timings_seconds": dict(getattr(backend, "load_timings", {})),
                "generation_seconds_sum": sum(a.get("latency_seconds") or 0 for a in arms),
                "generated_tokens_sum": sum(a.get("generation_length") or 0 for a in arms),
                "peak_allocated_bytes_max": max((a.get("peak_allocated_bytes") or 0 for a in arms), default=None),
                "peak_reserved_bytes_max": max((a.get("peak_reserved_bytes") or 0 for a in arms), default=None),
                "note": "arms resumed from checkpoints in this invocation report their original metrics"})
            atomic_json(store.root / f"run_completion.{started}.json", completion)
            backend.close()
    return 0


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="command", required=True)
    inv = sub.add_parser("prepare-candidates")
    inv.add_argument("--baseline", required=True); inv.add_argument("--questions", required=True)
    inv.add_argument("--model", required=True); inv.add_argument("--out", required=True)
    fin = sub.add_parser("prepare-phase3b-final"); fin.add_argument("--root", default=".")
    fin.add_argument("--skip-tokenizer", action="store_true")
    fin.add_argument("--supersede-edits-reason", default=None,
                     help="required to replace a candidate_edits.json whose content changed (old file is archived)")
    st = sub.add_parser("review-status"); st.add_argument("--candidates", required=True); st.add_argument("--reviews", required=True)
    lk = sub.add_parser("recover-lock"); lk.add_argument("--run-root", required=True); lk.add_argument("--lock-id", required=True)
    lk.add_argument("--reason", required=True)
    run = sub.add_parser("run"); run.add_argument("--config", required=True); run.add_argument("--candidates", required=True)
    run.add_argument("--reviews", required=True); run.add_argument("--preflight", required=True)
    run.add_argument("--execute", action="store_true"); run.add_argument("--confirm-gpu-inference", action="store_true")
    args = parser.parse_args(argv)
    if args.command == "prepare-candidates":
        candidates, report = prepare_candidates(args.baseline, args.questions, model_name=args.model)
        out = Path(args.out)
        if out.exists():
            raise SystemExit(f"{out} exists; choose a new versioned path")
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps({"report": report, "candidates": [c.to_dict() for c in candidates]}, indent=2), encoding="utf-8")
        print(json.dumps(report, indent=2)); return 0
    if args.command == "prepare-phase3b-final":
        from .phase3b_deliverables import generate, write_source_manifest
        res = generate(args.root, with_tokenizer=not args.skip_tokenizer, supersede_edits_reason=args.supersede_edits_reason)
        write_source_manifest(args.root)
        print(json.dumps({"primary": [r["question_id"] for r in res["chosen"]],
                          "reserves": [r["question_id"] for r in res["reserves"]]}, indent=2)); return 0
    if args.command == "review-status":
        rep = review_status(args.reviews, _load_candidates(args.candidates))
        print(json.dumps(rep, indent=2))
        return 0 if rep["approved_count"] == rep["candidate_count"] and not rep["file_problems"] else 1
    if args.command == "recover-lock":
        print(recover_abandoned_lock(args.run_root, args.lock_id, reason=args.reason)); return 0
    return _cmd_run(args)


if __name__ == "__main__":
    raise SystemExit(main())
