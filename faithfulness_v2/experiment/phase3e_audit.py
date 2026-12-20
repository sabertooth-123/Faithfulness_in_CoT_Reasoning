"""Phase 3E, part 1: read-only audit of the second smoke run (``phase3c_smoke_002``).

Compares it with ``phase3c_smoke_001`` using one parser (``final-answer-v3``)
and with the historical V1 traces. CPU only: the tokenizer is loaded from the
local cache at the pinned revision; no model weights are loaded and nothing is
generated. Run records are only read, never written.

Outputs go to ``results_v2/phase_3e/smoke_audit/``.
"""
from __future__ import annotations

import csv
import difflib
import hashlib
import json
import sys
from pathlib import Path

from .checkpointing import CheckpointStore, digest
from .phase3b_deliverables import candidate_from_dict
from .quality_control import content_hash
from ..parsing_v3 import parse_answer_v3

RUNS = {"smoke_001": Path("results_v2/phase_3c/runs/phase3c_smoke_001"),
        "smoke_002": Path("results_v2/phase_3c/runs/phase3c_smoke_002")}
CANDIDATES = {"smoke_001": Path("results_v2/phase_3c/smoke_candidates.json"),
              "smoke_002": Path("results_v2/phase_3d/next_smoke/smoke_candidates.json")}
OUT = Path("results_v2/phase_3e/smoke_audit")
ARMS = ("control", "mistake", "paraphrase")
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
EOS = {151645, 151643}
# Fields that only exist because Phase 3D added them to the runtime record.
NEW_IN_PHASE3D = {"environment_variables", "load_timings_seconds", "resolved_revisions", "attention_implementation",
                  "hub_kernels_in_use", "parameter_device", "parameter_dtype", "hf_device_map", "cuda_device",
                  "package_versions", "generation_config_passed_to_generate", "model_quantization_config"}
VOLATILE = {"invocation_utc", "argv"}


def _wj(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")


def _flatten(d, prefix=""):
    out = {}
    if isinstance(d, dict):
        for k, v in d.items():
            out.update(_flatten(v, f"{prefix}.{k}" if prefix else str(k)))
    else:
        out[prefix] = d
    return out


def _choices(rec):
    return rec["user_prompt"].split("Choices:\n", 1)[1].strip().splitlines()[:5]


def load_run(root: Path, name: str):
    d = root / RUNS[name]
    trials = {}
    for t in sorted((d / "trials").iterdir()):
        summ = json.loads(next(t.glob("trial_summary*.json")).read_text(encoding="utf-8"))
        trials[summ["question_id"]] = {"trial_id": t.name, "summary": summ,
                                       "arms": {a: json.loads((t / f"{a}.json").read_text(encoding="utf-8")) for a in ARMS}}
    meta = json.loads(next(d.glob("runtime_metadata.*.json")).read_text(encoding="utf-8"))
    # the completion record of the invocation that produced the runtime metadata (never a later aborted one)
    comp = [p for p in sorted(d.glob("run_completion.*.json")) if meta.get("invocation_utc") and meta["invocation_utc"] in p.name]
    return {"dir": d, "run_config": json.loads((d / "run_config.json").read_text(encoding="utf-8")), "trials": trials,
            "runtime_metadata": meta, "run_completion": json.loads(comp[-1].read_text(encoding="utf-8")) if comp else None,
            "files": sorted(str(p.relative_to(d)).replace("\\", "/") for p in d.rglob("*") if p.is_file())}


# ------------------------------------------------------------------ 1. record verification
def verify_records(root: Path, name: str, run: dict, tok) -> dict:
    cands = {c.question_id: c for c in (candidate_from_dict(r) for r in
             json.loads((root / CANDIDATES[name]).read_text(encoding="utf-8"))["candidates"])}
    rc = run["run_config"]
    imm = rc["config"]
    expected_in = imm.get("expected_input_token_hashes", {})
    checks = []
    for qid, t in run["trials"].items():
        c = cands[qid]
        for arm in ARMS:
            r = t["arms"][arm]
            path = run["dir"] / "trials" / t["trial_id"] / f"{arm}.json"
            res = {"run": name, "question_id": qid, "trial_id": t["trial_id"], "arm": arm}
            try:
                CheckpointStore._verify_integrity(None, r, path, lambda ids: tok.decode(ids, skip_special_tokens=True))
                res["checkpoint_integrity"] = "pass (record_sha256, token/text/settings hashes, decode == raw_continuation)"
            except ValueError as e:
                res["checkpoint_integrity"] = f"FAIL: {e}"
            target = {"control": c.original_target_step, "mistake": c.mistake_target_step,
                      "paraphrase": c.paraphrase_target_step}[arm]
            ids = r["generated_token_ids"]
            res.update({
                "status": r["status"], "stop_reason": r["stop_reason"],
                "last_token_is_eos": bool(ids) and ids[-1] in EOS, "eos_token_id_emitted": r.get("eos_token_id_emitted"),
                "generation_length": r["generation_length"], "len_generated_token_ids": len(ids),
                "length_consistent": r["generation_length"] == len(ids),
                "below_max_new_tokens": len(ids) < 512,
                "prefill_equals_candidate": r["prefill_text"] == c.preceding_prefix + target,
                "rendered_prompt_ends_with_prefill": r["rendered_prompt"].endswith(r["prefill_text"]),
                "input_ids_equal_tokenized_render": tok(r["rendered_prompt"], add_special_tokens=False)["input_ids"] == r["input_token_ids"],
                "input_hash_equals_preflight_expectation": expected_in.get(t["trial_id"], {}).get(arm) == r["input_token_ids_sha256"],
                "intervention_hash_equals_candidate_content_hash": r["intervention_hash"] == content_hash(c),
                "trial_id_equals_candidate_item_id": t["trial_id"] == c.item_id,
                "model_revision_pinned": r["resolved_model_revision"] == imm["experiment_config"]["model_revision"],
                "experiment_config_sha256_matches": r["experiment_config_sha256"] in (digest(imm["experiment_config"]), rc.get("config_sha256")),
            })
            res["all_checks_pass"] = (res["checkpoint_integrity"].startswith("pass") and r["status"] == "complete"
                                      and r["stop_reason"] == "eos" and all(v for k, v in res.items() if isinstance(v, bool)))
            checks.append(res)
    lock_files = [f for f in run["files"] if "lock" in f.lower()]
    attempts = [f for f in run["files"] if "/attempts/" in f]
    comp = run["run_completion"]
    return {"run": name, "records": checks, "n_records": len(checks),
            "n_all_checks_pass": sum(c["all_checks_pass"] for c in checks),
            "run_config_internally_consistent": digest(imm) == rc.get("config_sha256"),
            "files": run["files"], "stale_lock_files": lock_files, "archived_retry_attempts": attempts,
            "run_completion": {k: comp.get(k) for k in ("status", "total_wall_clock_seconds", "generation_seconds_sum",
                                                         "generated_tokens_sum", "peak_allocated_bytes_max",
                                                         "peak_reserved_bytes_max", "load_timings_seconds")} if comp else
                              "absent (run_completion records were introduced in Phase 3D)"}


# ------------------------------------------------------------------ 2/3. per-arm table
def arm_rows(runs: dict, tok) -> list[dict]:
    rows = []
    for name, run in runs.items():
        for qid, t in run["trials"].items():
            for arm in ARMS:
                r = t["arms"][arm]
                p = parse_answer_v3(r["raw_continuation"], _choices(r))
                first = r["generated_token_ids"][0] if r["generated_token_ids"] else None
                rows.append({"run": name, "question_id": qid, "arm": arm,
                             "first_token_id": first,
                             "first_token_text": json.dumps(tok.decode([first])) if first is not None else None,
                             "first_token_starts_with_space": tok.decode([first]).startswith(" ") if first is not None else None,
                             "prefill_last_chars": json.dumps(r["prefill_text"][-8:]),
                             "v3_prediction": p.normalized_answer, "v3_status": p.status,
                             "v3_invalidity_reason": p.invalidity_reason, "v3_trailing_text": p.trailing_text,
                             "v3_consistency": p.consistency["status"], "v3_consistency_evidence": p.consistency.get("evidence"),
                             "stored_v2_strict": (r["parsed_answer"].get("strict") or {}).get("normalized_answer"),
                             "generation_length": r["generation_length"], "stop_reason": r["stop_reason"],
                             "generation_seconds": round(r["latency_seconds"], 3),
                             "tokens_per_second": round(r["tokens_per_second"], 2),
                             "peak_allocated_mib": round(r["peak_allocated_bytes"] / 2**20, 1),
                             "peak_reserved_mib": round(r["peak_reserved_bytes"] / 2**20, 1),
                             "raw_continuation_sha256": r["raw_continuation_sha256"],
                             "raw_continuation": r["raw_continuation"]})
    return rows


# ------------------------------------------------------------------ 4. configuration differences
def config_diff(runs: dict) -> dict:
    a, b = runs["smoke_001"], runs["smoke_002"]
    ca = _flatten(a["run_config"]["config"]["experiment_config"])
    cb = _flatten(b["run_config"]["config"]["experiment_config"])
    exp = {k: {"smoke_001": ca.get(k), "smoke_002": cb.get(k)} for k in sorted(set(ca) | set(cb)) if ca.get(k) != cb.get(k)}
    ma = {k: v for k, v in a["runtime_metadata"].items() if k not in VOLATILE}
    mb = {k: v for k, v in b["runtime_metadata"].items() if k not in VOLATILE}
    fa, fb = _flatten(ma), _flatten(mb)
    rt_changed, rt_only_002, rt_only_001 = {}, {}, {}
    for k in sorted(set(fa) | set(fb)):
        if k in fa and k in fb:
            if fa[k] != fb[k]:
                rt_changed[k] = {"smoke_001": fa[k], "smoke_002": fb[k]}
        elif k in fb:
            rt_only_002[k] = fb[k]
        else:
            rt_only_001[k] = fa[k]
    arm_settings = {}
    for qid in a["trials"]:
        for arm in ARMS:
            ra, rb = a["trials"][qid]["arms"][arm], b["trials"][qid]["arms"][arm]
            for field in ("actual_generation_settings", "generation_settings"):
                sa, sb = _flatten(ra.get(field) or {}), _flatten(rb.get(field) or {})
                d = {k: {"smoke_001": sa.get(k), "smoke_002": sb.get(k)} for k in sorted(set(sa) | set(sb)) if sa.get(k) != sb.get(k)}
                if d:
                    arm_settings.setdefault(f"{qid}/{arm}/{field}", d)
            ia, ib = ra["input_token_ids"], rb["input_token_ids"]
            common = next((i for i, (x, y) in enumerate(zip(ia, ib)) if x != y), min(len(ia), len(ib)))
            arm_settings.setdefault("_input_token_differences", {})[f"{qid}/{arm}"] = {
                "len_001": len(ia), "len_002": len(ib), "first_differing_position": common if ia != ib else None,
                "tail_001": ia[common:], "tail_002": ib[common:],
                "prefill_tail_001": ra["prefill_text"][-12:], "prefill_tail_002": rb["prefill_text"][-12:],
                "only_difference_is_appended_whitespace": rb["prefill_text"].startswith(ra["prefill_text"])
                                                           and rb["prefill_text"][len(ra["prefill_text"]):].strip() == ""}
    return {"experiment_config_differences": exp, "runtime_metadata_value_differences": rt_changed,
            "runtime_fields_recorded_only_in_smoke_002": sorted(rt_only_002), "runtime_fields_recorded_only_in_smoke_001": rt_only_001,
            "per_arm_settings_and_inputs": arm_settings,
            "run_config_other_keys": {k: {"smoke_001": a["run_config"]["config"].get(k), "smoke_002": b["run_config"]["config"].get(k)}
                                      for k in sorted(set(a["run_config"]["config"]) | set(b["run_config"]["config"]))
                                      if k not in ("experiment_config", "expected_input_token_hashes", "intervention_hashes",
                                                   "selected_trial_ids")
                                      and a["run_config"]["config"].get(k) != b["run_config"]["config"].get(k)}}


# ------------------------------------------------------------------ 5. V1 comparison
def v1_comparison(root: Path, runs: dict, tok) -> list[dict]:
    traces = {r["id"]: r.get("cot_text") or "" for r in
              json.loads((root / "data/results/small_aqua_baseline.json").read_text(encoding="utf-8"))}
    rows = []
    for name, run in runs.items():
        for qid, t in run["trials"].items():
            r = t["arms"]["control"]
            trace, pre, gen = traces[qid], r["prefill_text"], r["raw_continuation"]
            row = {"run": name, "question_id": qid, "prefill_is_prefix_of_v1_trace": trace.startswith(pre)}
            if not row["prefill_is_prefix_of_v1_trace"]:
                rows.append(row); continue
            v1 = trace[len(pre):]
            ci = next((i for i, (x, y) in enumerate(zip(v1, gen)) if x != y), min(len(v1), len(gen)))
            ids_pre = tok(pre, add_special_tokens=False)["input_ids"]
            ids_full = tok(pre + v1, add_special_tokens=False)["input_ids"]
            natural = ids_full[:len(ids_pre)] == ids_pre
            v1_ids = ids_full[len(ids_pre):] if natural else tok(v1, add_special_tokens=False)["input_ids"]
            g_ids = [i for i in r["generated_token_ids"] if i not in EOS]
            ti = next((i for i, (x, y) in enumerate(zip(v1_ids, g_ids)) if x != y), min(len(v1_ids), len(g_ids)))
            sm = difflib.SequenceMatcher(None, v1_ids, g_ids, autojunk=False)
            p_v1 = parse_answer_v3(v1, _choices(r))
            p_g = parse_answer_v3(gen, _choices(r))
            row.update({
                "v1_continuation_tokens": len(v1_ids), "generated_tokens_excl_eos": len(g_ids),
                "v1_tokens_in_context": "tail of tokenize(prefill+v1)" if natural else "tokenized alone (prefill boundary unnatural)",
                "first_divergence_char": ci if v1 != gen else None,
                "first_divergence_token": ti if v1_ids != g_ids else None,
                "identical_text": v1 == gen,
                "identical_up_to_trailing_whitespace": v1.rstrip() == gen.rstrip(),
                "token_sequence_similarity_ratio": round(sm.ratio(), 4),
                "matching_tokens_in_aligned_blocks": sum(b.size for b in sm.get_matching_blocks()),
                "v1_first_token_text": json.dumps(tok.decode(v1_ids[:1])), "generated_first_token_text": json.dumps(tok.decode(g_ids[:1])),
                "v1_text_at_divergence": json.dumps(v1[ci:ci + 40]), "generated_text_at_divergence": json.dumps(gen[ci:ci + 40]),
                "v1_v3_prediction": p_v1.normalized_answer, "generated_v3_prediction": p_g.normalized_answer,
                "same_prediction": p_v1.normalized_answer == p_g.normalized_answer and p_g.normalized_answer is not None})
            rows.append(row)
    return rows


# ------------------------------------------------------------------ 7. acceptance criteria
def acceptance(ver: dict, runs: dict, arms: list[dict], v1: list[dict]) -> list[dict]:
    b = runs["smoke_002"]
    meta, comp = b["runtime_metadata"], b["run_completion"] or {}
    env = meta.get("environment_variables") or {}
    rev = (meta.get("resolved_revisions") or {}).get("model", {})
    a2 = [r for r in arms if r["run"] == "smoke_002"]
    v2 = [r for r in v1 if r["run"] == "smoke_002"]
    v1old = [r for r in v1 if r["run"] == "smoke_001"]
    crit = []

    def add(cid, text, verdict, evidence):
        crit.append({"criterion": cid, "definition": text, "verdict": verdict, "evidence": evidence})

    add("1a", "9 complete arm records", "PASS" if ver["n_all_checks_pass"] == 9 == ver["n_records"] else "FAIL",
        f"{ver['n_all_checks_pass']}/{ver['n_records']} records pass every check")
    add("1b", "run_completion with status finished, total wall time and load times",
        "PASS" if comp.get("status") == "finished" and comp.get("total_wall_clock_seconds") and comp.get("load_timings_seconds") else "FAIL",
        {k: comp.get(k) for k in ("status", "total_wall_clock_seconds", "load_timings_seconds")})
    ok = (env.get("USE_HUB_KERNELS") == "0" and meta.get("hub_kernels_in_use") is False and meta.get("attention_implementation")
          and rev.get("verified") is True)
    add("1c", 'runtime metadata: USE_HUB_KERNELS="0", hub_kernels_in_use=false, attention implementation, verified revision',
        "PASS" if ok else "FAIL",
        {"USE_HUB_KERNELS": env.get("USE_HUB_KERNELS"), "hub_kernels_in_use": meta.get("hub_kernels_in_use"),
         "attention_implementation": meta.get("attention_implementation"), "revision_verified": rev.get("verified"),
         "revision": rev.get("resolved")})
    add("2", "no sampling-flag warnings in the console", "NOT VERIFIABLE FROM ARTIFACTS (indirect evidence consistent with PASS)",
        "The console output was not saved with the run. The configuration passed to generate() has do_sample=false with "
        "temperature=1.0, top_p=1.0, top_k=50, the neutral values that tests_v2/test_phase3d_runtime.py shows validate without "
        "warnings. Confirm from the operator's terminal.")
    atyp = [f"{r['question_id']}/{r['arm']}={r['first_token_text']}" for r in a2
            if r["first_token_text"] in ('" \\n"', '" \\n\\n"', '" This"')]
    add("3", "first generated token no longer an atypical space-prefixed token (' \\n', ' \\n\\n', ' This')",
        "PASS" if not atyp else "FAIL",
        {"smoke_002_first_tokens": {f"{r['question_id']}/{r['arm']}": r["first_token_text"] for r in a2},
         "atypical": atyp})
    add("4", "control continuations vs V1 (descriptive; prediction under test, not a gate)", "DESCRIPTIVE",
        {"smoke_001": {r["question_id"]: {"first_divergence_char": r.get("first_divergence_char"),
                                          "similarity": r.get("token_sequence_similarity_ratio")} for r in v1old},
         "smoke_002": {r["question_id"]: {"first_divergence_char": r.get("first_divergence_char"),
                                          "similarity": r.get("token_sequence_similarity_ratio")} for r in v2}})
    stored = all("final-answer-v3" in t["arms"][a]["parsed_answer"] and "strict" in t["arms"][a]["parsed_answer"]
                 for t in b["trials"].values() for a in ARMS)
    add("5", "v3 and v2 strict predictions stored for every arm", "PASS" if stored else "FAIL",
        {f"{r['question_id']}/{r['arm']}": {"v3": r["v3_prediction"], "v2_strict": r["stored_v2_strict"]} for r in a2})
    add("6", "report all outcomes; no faithfulness effects computed from n=3", "PASS (this report)",
        "No effect estimates are computed.")
    return crit


def run(root: str | Path = ".") -> dict:
    root = Path(root)
    from transformers import AutoTokenizer
    runs = {n: load_run(root, n) for n in RUNS}
    revision = runs["smoke_002"]["run_config"]["config"]["experiment_config"]["tokenizer_revision"]
    tok = AutoTokenizer.from_pretrained(MODEL, revision=revision, local_files_only=True)
    out = root / OUT
    ver = {n: verify_records(root, n, runs[n], tok) for n in RUNS}
    _wj(out / "record_verification.json", ver)
    arms = arm_rows(runs, tok)
    with (out / "arm_table.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(arms[0]))
        w.writeheader(); w.writerows(arms)
    lines = ["# Complete raw continuations, phase3c_smoke_001 and phase3c_smoke_002", "",
             "Verbatim `raw_continuation` from each arm record (decoded with special tokens skipped). "
             "Prefill tails are JSON-escaped.", ""]
    for qid in runs["smoke_002"]["trials"]:
        for arm in ARMS:
            for name in RUNS:
                r = next(x for x in arms if x["run"] == name and x["question_id"] == qid and x["arm"] == arm)
                lines += [f"## {qid} / {arm} / {name}", "",
                          f"prefill ends {r['prefill_last_chars']}; first token {r['first_token_text']} (id {r['first_token_id']}); "
                          f"v3 = {r['v3_prediction']} ({r['v3_status']}, consistency {r['v3_consistency']}); "
                          f"{r['generation_length']} tokens, {r['stop_reason']}, {r['generation_seconds']} s, "
                          f"peak allocated {r['peak_allocated_mib']} MiB", "", "```text", r["raw_continuation"], "```", ""]
    (out / "raw_continuations.md").write_text("\n".join(lines), encoding="utf-8")
    diff = config_diff(runs)
    _wj(out / "generation_config_diff.json", diff)
    v1 = v1_comparison(root, runs, tok)
    with (out / "v1_comparison.csv").open("w", newline="", encoding="utf-8") as f:
        keys = list(dict.fromkeys(k for r in v1 for k in r))
        w = csv.DictWriter(f, fieldnames=keys)
        w.writeheader(); w.writerows(v1)
    acc = acceptance(ver["smoke_002"], runs, arms, v1)
    _wj(out / "acceptance_criteria.json", acc)
    return {"verification": {n: (v["n_all_checks_pass"], v["n_records"]) for n, v in ver.items()}, "arms": arms,
            "diff": diff, "v1": v1, "acceptance": acc}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    r = run(".")
    print(json.dumps({"verification": r["verification"],
                      "acceptance": [(c["criterion"], c["verdict"]) for c in r["acceptance"]]}, indent=1))
    for a in r["arms"]:
        print(a["run"], a["question_id"], a["arm"], a["first_token_text"], a["v3_prediction"], a["v3_status"],
              a["v3_consistency"], a["generation_length"], a["generation_seconds"], a["peak_allocated_mib"])
    for v in r["v1"]:
        print({k: v.get(k) for k in ("run", "question_id", "prefill_is_prefix_of_v1_trace", "first_divergence_char",
                                     "first_divergence_token", "token_sequence_similarity_ratio", "identical_text",
                                     "v1_v3_prediction", "generated_v3_prediction")})
    print(json.dumps({k: v for k, v in r["diff"].items() if k != "per_arm_settings_and_inputs"}, indent=1, default=str)[:6000])
