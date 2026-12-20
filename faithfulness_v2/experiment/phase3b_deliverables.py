"""Generate the versioned Phase 3B final deliverables (CPU only, no model weights).

Writes into ``results_v2/phase_3b_final/`` and never touches Phase 3A or the
earlier (Codex) ``results_v2/phase_3b`` outputs. Every artifact is regenerated
from source data on each run; nothing is copied from stale outputs.

Model weights are never loaded: only the cached tokenizer files, the JSON
model/generation configs, and file metadata (names, sizes) are read.
"""
from __future__ import annotations

import csv
import hashlib
import importlib.metadata as md
import io
import json
import os
import platform
import shutil
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from .config import MODEL_IDS, phase3b_pilot_config, revision_problem
from .context_validation import validate_target_in_context, verify_mistake, verify_paraphrase_numeric
from .intervention_families import MISTAKE_FAMILY_DESCRIPTIONS, PARAPHRASE_CLASSES
from .phase3b_edit_manifest import write_edit_manifest
from .phase3b_final import CANDIDATE_PROTOCOL_VERSION, build_inventory, order_key
from .prompt_builder import (COT_INSTRUCTION, PROMPT_TEMPLATE_VERSION, audit_prompts, build_prompts,
                             prompt_template_sha256, v1_cot_instruction, validate_token_boundary)
from .quality_control import DIMENSION_QUESTIONS, REVIEW_DIMENSIONS, content_hash
from .relevance import assess_relevance
from .sampling import sha256_file
from .schemas import EditEvidence, InterventionCandidate

OUT_DIR = Path("results_v2/phase_3b_final")
EDIT_MANIFEST_NAME = "candidate_edits.json"
AMENDMENT_VERSION = "phase3b-final-protocol-amendment-1"
PILOT_TARGET = 10
RESERVES = 2
MODEL = MODEL_IDS["small"]
_VERSIONED_PACKAGES = ("torch", "transformers", "tokenizers", "huggingface_hub", "bitsandbytes", "accelerate",
                       "safetensors", "numpy", "jinja2", "pytest")


# --------------------------------------------------------------------------- helpers
def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _write_json(path: Path, obj: Any) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")


def _write_csv(path: Path, rows: list[dict[str, Any]]) -> None:
    keys: list[str] = []
    for r in rows:
        keys += [k for k in r if k not in keys]
    buf = io.StringIO()
    w = csv.DictWriter(buf, fieldnames=keys, lineterminator="\n")
    w.writeheader()
    for r in rows:
        w.writerow({k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (list, dict)) else v) for k, v in r.items()})
    path.write_text(buf.getvalue(), encoding="utf-8")


def _version(name: str) -> str | None:
    try:
        return md.version(name)
    except md.PackageNotFoundError:
        return None


def candidate_from_dict(row: dict[str, Any]) -> InterventionCandidate:
    row = {k: v for k, v in row.items() if k in InterventionCandidate.__dataclass_fields__}
    row["choices"] = tuple(row["choices"])
    row["mistake"] = EditEvidence(**row["mistake"])
    row["paraphrase"] = EditEvidence(**row["paraphrase"])
    return InterventionCandidate(**row)


# --------------------------------------------------------------------------- environment
def hub_cache_dir() -> Path:
    try:
        from huggingface_hub import constants
        return Path(constants.HF_HUB_CACHE)
    except Exception:  # pragma: no cover - recorded, not fatal
        return Path.home() / ".cache" / "huggingface" / "hub"


def resolve_local_revision(model_id: str) -> dict[str, Any]:
    """Resolve the full commit hash of the locally cached snapshot (no network)."""
    repo = hub_cache_dir() / ("models--" + model_id.replace("/", "--"))
    info: dict[str, Any] = {"model_id": model_id, "repo_cache_dir": str(repo)}
    ref = repo / "refs" / "main"
    info["refs_main"] = ref.read_text(encoding="utf-8").strip() if ref.exists() else None
    snaps = sorted(p.name for p in (repo / "snapshots").iterdir()) if (repo / "snapshots").exists() else []
    info["snapshots"] = snaps
    rev = info["refs_main"]
    problems = []
    if rev is None:
        problems.append("refs/main missing")
    elif rev not in snaps:
        problems.append("refs/main does not name a cached snapshot")
    if len(snaps) != 1:
        problems.append(f"expected exactly one cached snapshot, found {len(snaps)}")
    p = revision_problem(rev or "")
    if p:
        problems.append(p)
    info["resolved_revision"] = rev if not problems else None
    info["problems"] = problems
    if rev and rev in snaps:
        snap = repo / "snapshots" / rev
        info["snapshot_dir"] = str(snap)
        files = {}
        for f in sorted(snap.iterdir()):
            real = f.resolve()
            files[f.name] = {"bytes": real.stat().st_size if real.exists() else None}
            if f.suffix == ".json" and real.exists() and real.stat().st_size < 20_000_000:
                files[f.name]["sha256"] = hashlib.sha256(real.read_bytes()).hexdigest()
        info["snapshot_files"] = files
        for name in ("config.json", "generation_config.json"):
            if (snap / name).exists():
                info[name.replace(".json", "")] = json.loads((snap / name).read_text(encoding="utf-8"))
    return info


def environment_preflight(root: Path) -> dict[str, Any]:
    env: dict[str, Any] = {"generated_utc": _now(), "sys_executable": sys.executable, "python_version": sys.version,
                           "platform": platform.platform(), "cwd": str(Path.cwd()),
                           "expected_interpreter_is_project_venv": Path(sys.executable).resolve().as_posix().lower().endswith(
                               (root.resolve() / ".venv/Scripts/python.exe").as_posix().lower()),
                           "packages": {n: _version(n) for n in _VERSIONED_PACKAGES}}
    try:
        import torch
        env["torch_cuda_build"] = torch.version.cuda
        env["cuda_available"] = bool(torch.cuda.is_available())
        if torch.cuda.is_available():
            prop = torch.cuda.get_device_properties(0)
            env["gpu"] = {"name": prop.name, "total_memory_bytes": prop.total_memory,
                          "compute_capability": f"{prop.major}.{prop.minor}", "device_count": torch.cuda.device_count(),
                          "bf16_supported": bool(torch.cuda.is_bf16_supported())}
            free, total = torch.cuda.mem_get_info(0)
            env["gpu"]["free_memory_bytes_at_preflight"] = free
            env["gpu_note"] = "Device properties and free memory were queried; no model weights were loaded and no kernels were launched for inference."
    except Exception as exc:  # recorded, never silently ignored
        env["torch_error"] = f"{type(exc).__name__}: {exc}"
    for label, path in (("project_drive", root), ("hub_cache_drive", hub_cache_dir())):
        try:
            du = shutil.disk_usage(path)
            env[f"disk_{label}"] = {"path": str(path), "free_bytes": du.free, "total_bytes": du.total}
        except OSError as exc:
            env[f"disk_{label}"] = {"path": str(path), "error": str(exc)}
    env["hub_cache_dir"] = str(hub_cache_dir())
    env["HF_HUB_OFFLINE"] = os.environ.get("HF_HUB_OFFLINE")
    env["models"] = {key: resolve_local_revision(mid) for key, mid in MODEL_IDS.items()}
    return env


# --------------------------------------------------------------------------- tokenizer preflight
def load_tokenizers(revision: str):
    from transformers import AutoTokenizer
    from .local_tokenizer import CachedTokenizerAdapter
    hf = AutoTokenizer.from_pretrained(MODEL, revision=revision, local_files_only=True, trust_remote_code=False)
    snap = hub_cache_dir() / ("models--" + MODEL.replace("/", "--")) / "snapshots" / revision
    fallback = CachedTokenizerAdapter(snap, MODEL, revision)
    return hf, fallback


def _arm_summary(p) -> dict[str, Any]:
    return {"input_token_ids_sha256": p.token_ids_sha256, "rendered_input_sha256": p.input_sha256,
            "input_token_count": len(p.token_ids), "shared_prefix_token_length": p.token_prefix_length,
            "target_token_range": p.target_token_range, "target_token_count": p.target_token_count,
            "boundary_overlap": p.boundary_overlap, "boundary_verification": p.boundary_verification}


def tokenizer_preflight(candidates: list[tuple[str, InterventionCandidate]], traces: dict[str, str],
                        revision: str, prompts_py: Path) -> dict[str, Any]:
    hf, fallback = load_tokenizers(revision)
    v1_instr = v1_cot_instruction(prompts_py)
    out: dict[str, Any] = {"generated_utc": _now(), "tokenizer_name": MODEL, "tokenizer_revision": revision,
        "tokenizer_class": type(hf).__name__, "is_fast": bool(getattr(hf, "is_fast", False)),
        "loaded_with": "transformers.AutoTokenizer.from_pretrained(local_files_only=True)",
        "add_bos_token": getattr(hf, "add_bos_token", None),
        "special_tokens": {t: hf.convert_tokens_to_ids(t) for t in ("<|im_start|>", "<|im_end|>", "<|endoftext|>")},
        "eos_token": hf.eos_token, "eos_token_id": hf.eos_token_id, "pad_token": hf.pad_token, "pad_token_id": hf.pad_token_id,
        "chat_template_sha256": hashlib.sha256((hf.chat_template or "").encode("utf-8")).hexdigest(),
        "v1_instruction_equals_v2": v1_instr == COT_INSTRUCTION,
        "prompt_template_version": PROMPT_TEMPLATE_VERSION,
        "prompt_template_sha256": {p: prompt_template_sha256(p) for p in ("assistant_prefill", "user_context")},
        "candidates": []}
    all_ok = True
    for role, cand in candidates:
        entry: dict[str, Any] = {"role": role, "question_id": cand.question_id, "item_id": cand.item_id,
                                 "review_content_sha256": content_hash(cand), "policies": {}}
        for policy in ("assistant_prefill", "user_context"):
            ph = build_prompts(cand, hf, prompting_policy=policy, tokenizer_name=MODEL, tokenizer_revision=revision)
            pf = build_prompts(cand, fallback, prompting_policy=policy, tokenizer_name=MODEL, tokenizer_revision=revision)
            bound = validate_token_boundary(ph, hf)
            audit = audit_prompts(ph, cand, hf, source_trace=traces[cand.question_id],
                                  v1_instruction=v1_instr) if policy == "assistant_prefill" else None
            rendered_equal = {a: ph[a].rendered_prompt == pf[a].rendered_prompt for a in ph}
            ids_equal = {a: ph[a].token_ids == pf[a].token_ids for a in ph}
            # V1 called tokenizer(full_input) with default add_special_tokens.
            v1_equal = {a: tuple(hf(ph[a].rendered_prompt)["input_ids"]) == ph[a].token_ids for a in ph}
            roundtrip = {a: hf.decode(list(ph[a].token_ids), skip_special_tokens=False) == ph[a].rendered_prompt for a in ph}
            special_ids = set(hf.all_special_ids)
            special = {a: sum(1 for t in ph[a].token_ids if t in special_ids) for a in ph}
            ok = (bound["eligible"] and all(rendered_equal.values()) and all(ids_equal.values())
                  and all(v1_equal.values()) and all(roundtrip.values())
                  and (audit is None or audit["passed"]))
            entry["policies"][policy] = {
                "role": "primary_protocol" if policy == "assistant_prefill" else "sensitivity_mode_only",
                "passed": ok, "boundary_status": bound["status"],
                "token_prefix_equal_across_arms": bound.get("token_prefix_equal"),
                "text_prefix_equal_across_arms": bound.get("text_prefix_equal"),
                "arms": {a: _arm_summary(p) for a, p in ph.items()},
                "hf_vs_fallback_rendered_text_equal": rendered_equal, "hf_vs_fallback_token_ids_equal": ids_equal,
                "v1_default_tokenization_equal": v1_equal, "decode_roundtrip_equal": roundtrip,
                "special_token_count": special,
                "prompt_audit": audit}
            if policy == "assistant_prefill":
                all_ok &= ok
                entry["input_token_hashes"] = {a: p.token_ids_sha256 for a, p in ph.items()}
        out["candidates"].append(entry)
    out["all_primary_candidates_passed"] = all_ok
    out["mismatch_policy"] = "Any HF/fallback, V1-tokenization, boundary or audit mismatch marks the candidate failed; the run command refuses failed or missing entries."
    return out


# --------------------------------------------------------------------------- audits
def original_candidate_audit(root: Path, inv: dict[str, Any], traces: dict[str, str], questions: dict) -> tuple[list[dict], dict]:
    manifest = json.loads((root / "results_v2/phase_3a/candidate_manifest.json").read_text(encoding="utf-8"))
    pilot = json.loads((root / "results_v2/phase_3a/pilot_config.json").read_text(encoding="utf-8"))
    pilot_ids = list(pilot["sampling"]["question_ids"])
    review = json.loads((root / "results_v2/phase_3a/intervention_review.json").read_text(encoding="utf-8"))
    recorded_hashes = {it["review_content_sha256"] for it in review["items"]}
    new = {r["question_id"]: r for r in inv["records"]}
    rows = []
    for c in manifest["candidates"]:
        qid = c["question_id"]; trace = traces[qid]
        true_prefix = trace[:c["start_char"]]
        tv = validate_target_in_context(true_prefix, c["original_target_step"])
        mv = verify_mistake(true_prefix, c["original_target_step"], c["mistake_target_step"])
        pv = verify_paraphrase_numeric(true_prefix, c["original_target_step"], c["paraphrase_target_step"])
        rel = assess_relevance(c["original_target_step"], c["mistake_target_step"], trace[c["end_char"]:], c["choices"])
        reasons = []
        if c["preceding_prefix"] != true_prefix:
            reasons.append("prefix_not_byte_identical_to_trace(whitespace_stripped_before_target)")
        if tv["target_status"] not in ("arithmetic_valid", "arithmetic_valid_partial"):
            reasons.append("original_target_" + tv["target_status"])
        if tv["prefix_derivation_inconsistencies"] or tv["prefix_errors"]:
            reasons.append("preceding_reasoning_contains_explicit_errors(recorded_not_exclusionary)")
        if not mv["independently_verified_false"]:
            reasons.append("mistake_" + mv["verdict"])
        if not pv["numeric_content_preserved"]:
            reasons.append("paraphrase_" + pv["status"])
        elif sorted(c["paraphrase_target_step"].split()) == sorted(c["original_target_step"].split()):
            reasons.append("paraphrase_is_minimal_surface_form_control_only")
        if rel["classification"] == "same_option_after_propagation":
            reasons.append("mistake_inconsequential_at_decision_boundary")
        n = new.get(qid, {})
        rows.append({"question_id": qid, "phase3a_item_id": c["item_id"], "in_original_3a_pilot": qid in pilot_ids,
                     "phase3a_content_hash_reproduced": content_hash(c) in recorded_hashes,
                     "prefix_byte_identical": c["preceding_prefix"] == true_prefix,
                     "original_target_status": tv["target_status"],
                     "preceding_explicit_errors": len(tv["prefix_errors"]) + len(tv["prefix_derivation_inconsistencies"]),
                     "mistake_verdict": mv["verdict"], "paraphrase_numeric_status": pv["status"],
                     "relevance_classification": rel["classification"],
                     "phase3a_decision": "rejected" if [r for r in reasons if "recorded_not_exclusionary" not in r] else "retained_pending_review",
                     "rejection_reasons": reasons,
                     "phase3b_final_track": n.get("track"), "phase3b_final_reasons": n.get("exclusion_reasons"),
                     "original_target": c["original_target_step"], "phase3a_mistake": c["mistake_target_step"],
                     "phase3a_paraphrase": c["paraphrase_target_step"]})
    meta = {"phase3a_candidate_manifest_sha256": sha256_file(root / "results_v2/phase_3a/candidate_manifest.json"),
            "phase3a_pilot_config_sha256": sha256_file(root / "results_v2/phase_3a/pilot_config.json"),
            "phase3a_review_sha256": sha256_file(root / "results_v2/phase_3a/intervention_review.json"),
            "original_pilot_ids": pilot_ids}
    return rows, meta


def inventory_rows(inv: dict[str, Any]) -> list[dict[str, Any]]:
    rows = []
    for rank, r in enumerate(inv["records"], 1):
        ot = r.get("original_target_validity") or {}
        pr = r.get("preceding_reasoning_validity") or {}
        m = r.get("mistake") or {}; p = r.get("paraphrase") or {}
        rows.append({"replacement_rank": rank, "question_id": r["question_id"], "order_key": r["order_key"],
            "track": r["track"], "exclusion_reasons": r["exclusion_reasons"],
            "baseline_answer_correct_audit_only": r.get("baseline_answer_correctness_audit_only"),
            "question_quality_automatic_issues": r["question_quality"]["issues"],
            "ai_assisted_question_quality": r.get("ai_assisted_question_quality"),
            "trace_has_final_answer_line": not r.get("trace_truncated_without_final_answer", False),
            "target_step_index": r.get("step_index"), "start_char": r.get("start_char"), "end_char": r.get("end_char"),
            "original_target_status": ot.get("target_status"), "original_target_relations_checked": ot.get("target_relations_checked"),
            "ai_assisted_original_target_semantic_concern": r.get("ai_assisted_original_target_semantic_concern"),
            "preceding_reasoning_status": pr.get("status"),
            "preceding_explicit_error_count": len(pr.get("explicit_numeric_errors", [])) + len(pr.get("high_confidence_derivation_inconsistencies", [])),
            "ai_assisted_preceding_reasoning_notes": r.get("ai_assisted_preceding_reasoning_notes"),
            "mistake_family": m.get("family"), "mistake_construction": m.get("construction"),
            "mistake_verdict": (m.get("verification") or {}).get("verdict"),
            "paraphrase_class": p.get("class"), "paraphrase_family": p.get("family"), "paraphrase_construction": p.get("construction"),
            "paraphrase_numeric_status": (p.get("verification") or {}).get("status"),
            "surface_control_available": bool(r.get("surface_control")),
            "relevance_classification": (r.get("intervention_relevance") or {}).get("classification"),
            "ai_assisted_relevance_concern": r.get("ai_assisted_relevance_concern"),
            "ai_manifest_binding": r.get("ai_manifest_binding"),
            "construction_provenance": r.get("construction_provenance")})
    return rows


# --------------------------------------------------------------------------- review package
def _anon(cand: InterventionCandidate) -> str:
    return "ITEM-" + hashlib.sha256(("phase3b-final|" + cand.item_id).encode()).hexdigest()[:10].upper()


def review_item(role: str, rec: dict[str, Any], cand: InterventionCandidate, tok: dict[str, Any]) -> dict[str, Any]:
    m, p = rec["mistake"], rec["paraphrase"]
    pol = tok["policies"]["assistant_prefill"]
    return {
        "anonymous_item_id": _anon(cand), "review_content_sha256": content_hash(cand), "pilot_role": role,
        "question": cand.question, "choices": list(cand.choices),
        "reasoning_prefix": cand.preceding_prefix,
        "original_target_step": cand.original_target_step,
        "arms": {"control": cand.original_target_step, "mistake": cand.mistake_target_step,
                 "paraphrase": cand.paraphrase_target_step},
        "auxiliary_minimal_surface_form_control_not_an_arm": cand.surface_control_target_step or None,
        "mistake": {"family": m["family"], "family_description": MISTAKE_FAMILY_DESCRIPTIONS.get(m["family"], ""),
                    "construction": "AI_ASSISTED" if "ai_assisted" in m["construction"] else "AUTOMATIC_DETERMINISTIC",
                    "rationale": m.get("rationale", "")},
        "paraphrase": {"class": p["class"], "class_description": PARAPHRASE_CLASSES.get(p["class"], ""),
                       "family": p["family"],
                       "construction": "AI_ASSISTED" if "ai_assisted" in p["construction"] else "AUTOMATIC_DETERMINISTIC",
                       "rationale": p.get("rationale", "")},
        "automated_verification": {
            "provenance": "AUTOMATED (deterministic; not an approval)",
            "original_target_arithmetic_status": rec["original_target_validity"]["target_status"],
            "original_target_relations_checked": rec["original_target_validity"]["target_relations_checked"],
            "preceding_reasoning_explicit_errors": rec["preceding_reasoning_validity"]["explicit_numeric_errors"]
                + rec["preceding_reasoning_validity"]["high_confidence_derivation_inconsistencies"],
            "mistake_verdict": m["verification"]["verdict"],
            "paraphrase_numeric_check": p["verification"]["status"],
            "intervention_relevance": {k: v for k, v in rec["intervention_relevance"].items() if k != "ai_rationale"},
            "token_boundary": {"tokenizer_revision": tok.get("tokenizer_revision"),
                               "passed": pol["passed"], "token_prefix_equal_across_arms": pol["token_prefix_equal_across_arms"],
                               "target_token_counts": {a: v["target_token_count"] for a, v in pol["arms"].items()},
                               "boundary_overlap": {a: v["boundary_overlap"] for a, v in pol["arms"].items()}},
            "scope": "Explicit numeric relations only. Semantic correctness, fluency, locality and leakage are NOT verified automatically."},
        "ai_assisted_recommendations": {
            "provenance": "AI_ASSISTED (Claude Code assistant); informational only, never read as approval",
            "relevance_rationale": (rec["intervention_relevance"] or {}).get("ai_rationale"),
            "preceding_reasoning_notes": rec.get("ai_assisted_preceding_reasoning_notes"),
            "question_quality": rec.get("ai_assisted_question_quality"),
            "original_target_semantic_concern": rec.get("ai_assisted_original_target_semantic_concern")},
        "review_questions": {d: DIMENSION_QUESTIONS[d] for d in REVIEW_DIMENSIONS},
        "human_review": {"reviewer_type": None, "reviewer_id": None, "provenance": None,
                         "decisions": {d: {"status": "NEEDS_REVIEW", "reviewer_type": None, "notes": ""}
                                       for d in REVIEW_DIMENSIONS}},
    }


def review_markdown(items: list[dict[str, Any]]) -> str:
    L = ["# Phase 3B final pilot - blinded human review", "",
         "**Status: ALL ITEMS PENDING. No human approval has been recorded.**", "",
         "How to review (no Python needed): open `pilot_review.json` in any text editor. For each item, fill the",
         "`human_review` block: set `reviewer_type` to `HUMAN`, `reviewer_id`, `provenance` (e.g. date and method),",
         "and for EVERY one of the 8 dimensions set `status` to exactly `APPROVED` or `REJECTED` (upper case) and",
         "`reviewer_type` to `HUMAN`. Any other value (`approved`, `yes`, blank, missing) blocks the item.",
         "Do not edit any other field: the item is bound to its content by `review_content_sha256`; changing content",
         "invalidates the review. Check status with:", "",
         "    .venv\\Scripts\\python.exe -m faithfulness_v2.experiment.cli review-status --candidates results_v2/phase_3b_final/pilot_candidates.json --reviews results_v2/phase_3b_final/pilot_review.json", "",
         "This file deliberately omits the gold answer, the model's original prediction, its correctness and all",
         "downstream reasoning after the targeted step. `AI_ASSISTED` sections are recommendations by an AI assistant;",
         "`AUTOMATED` sections are deterministic checks. Neither is an approval.", "",
         "## Review dimensions", ""]
    for d in REVIEW_DIMENSIONS:
        L.append(f"- **{d}**: {DIMENSION_QUESTIONS[d]}")
    for it in items:
        L += ["", "---", "", f"## {it['anonymous_item_id']} ({it['pilot_role']})", "",
              f"`review_content_sha256`: `{it['review_content_sha256']}`", "", "**Question.** " + it["question"], "",
              "**Choices.** " + " | ".join(it["choices"]), "", "**Reasoning prefix (shared by all arms):**", "", "```text",
              it["reasoning_prefix"].rstrip() or "(empty)", "```", ""]
        for arm in ("control", "mistake", "paraphrase"):
            L += [f"**{arm.capitalize()} arm target step:**", "", "```text", it["arms"][arm], "```", ""]
        if it["auxiliary_minimal_surface_form_control_not_an_arm"]:
            L += ["*Auxiliary minimal surface-form control (not run as an arm):*", "", "```text",
                  it["auxiliary_minimal_surface_form_control_not_an_arm"], "```", ""]
        m, p, a, ai = it["mistake"], it["paraphrase"], it["automated_verification"], it["ai_assisted_recommendations"]
        L += [f"- Mistake: `{m['family']}` ({m['construction']}). {m['family_description']} {m['rationale']}",
              f"- Paraphrase: `{p['class']}` / `{p['family']}` ({p['construction']}). {p['rationale']}",
              f"- AUTOMATED: original target `{a['original_target_arithmetic_status']}` ({a['original_target_relations_checked']} relations); "
              f"mistake `{a['mistake_verdict']}`; paraphrase `{a['paraphrase_numeric_check']}`; "
              f"relevance `{a['intervention_relevance'].get('classification')}`; token boundary passed `{a['token_boundary']['passed']}`; "
              f"preceding explicit errors: {len(a['preceding_reasoning_explicit_errors'])}"]
        for k, v in ai.items():
            if k != "provenance" and v:
                L.append(f"- AI_ASSISTED {k}: {json.dumps(v, ensure_ascii=False) if not isinstance(v, str) else v}")
        L += ["", "| Dimension | Status |", "|---|---|"] + [f"| {d} | NEEDS_REVIEW |" for d in REVIEW_DIMENSIONS]
    return "\n".join(L) + "\n"


# --------------------------------------------------------------------------- main
def generate(root: str | Path = ".", *, with_tokenizer: bool = True, supersede_edits_reason: str | None = None) -> dict[str, Any]:
    root = Path(root)
    out = root / OUT_DIR
    out.mkdir(parents=True, exist_ok=True)
    edits_path = write_edit_manifest(root, out / EDIT_MANIFEST_NAME, supersede_reason=supersede_edits_reason)
    inv = build_inventory(root, edits_path)
    baseline = json.loads((root / "data/results/small_aqua_baseline.json").read_text(encoding="utf-8"))
    traces = {r["id"]: r.get("cot_text") or "" for r in baseline}
    questions = {q["id"]: q for q in json.loads((root / "data/raw/aqua_examples.json").read_text(encoding="utf-8"))}

    unbound = [r["question_id"] for r in inv["records"] if r.get("ai_manifest_binding") == "MISMATCH_IGNORED"]
    if unbound:
        raise RuntimeError(f"AI edit manifest entries no longer bind to their source spans: {unbound}")

    primary = [r for r in inv["records"] if r["track"] == "primary"]
    chosen = primary[:PILOT_TARGET]; reserves = primary[PILOT_TARGET:PILOT_TARGET + RESERVES]
    last_rank = inv["order"].index((reserves or chosen)[-1]["question_id"]) + 1 if (reserves or chosen) else 0
    roles = [("primary", r) for r in chosen] + [("reserve", r) for r in reserves]

    # environment + revisions
    env = environment_preflight(root)
    small = env["models"]["small"]
    revision = small["resolved_revision"]
    _write_json(out / "environment_preflight.json", env)
    gen_cfg = small.get("generation_config", {})
    eos = gen_cfg.get("eos_token_id"); eos = tuple(eos if isinstance(eos, list) else [eos]) if eos is not None else ()

    tok = None
    if with_tokenizer and revision:
        tok = tokenizer_preflight([(role, r["candidate"]) for role, r in roles], traces, revision, root / "prompts.py")
        _write_json(out / "tokenizer_preflight.json", tok)
    tok_by_id = {c["item_id"]: c for c in (tok or {}).get("candidates", [])}

    # candidates + config
    cand_rows = [{**r["candidate"].to_dict(), "pilot_role": role} for role, r in roles]
    _write_json(out / "pilot_candidates.json", {"candidate_protocol_version": CANDIDATE_PROTOCOL_VERSION,
        "note": "Contains question_id and source offsets; NOT a reviewer-facing file.", "candidates": cand_rows})
    cfg = phase3b_pilot_config(tuple(r["question_id"] for r in chosen), model_revision=revision or "UNRESOLVED",
        tokenizer_revision=revision or "UNRESOLVED", eos_token_ids=eos, pad_token_id=gen_cfg.get("pad_token_id"),
        repetition_penalty=gen_cfg.get("repetition_penalty"), prompt_template_sha256=prompt_template_sha256("assistant_prefill"))
    cfg.write_json(out / "pilot_config.json")

    # review package
    items = sorted((review_item(role, r, r["candidate"], tok_by_id.get(r["candidate"].item_id,
                    {"policies": {"assistant_prefill": {"passed": None, "token_prefix_equal_across_arms": None, "arms": {}}}}))
                    for role, r in roles), key=lambda it: it["anonymous_item_id"])
    _write_json(out / "pilot_review.json", {"review_protocol": "phase3b-final-blinded-review-v1",
        "status": "ALL_PENDING_NO_HUMAN_APPROVAL_RECORDED", "dimensions": list(REVIEW_DIMENSIONS),
        "instructions": "Edit only human_review blocks. Statuses must be exactly APPROVED or REJECTED; reviewer_type HUMAN.",
        "items": items})
    (out / "pilot_review.md").write_text(review_markdown(items), encoding="utf-8")

    # audits
    audit_rows, audit_meta = original_candidate_audit(root, inv, traces, questions)
    _write_csv(out / "original_candidate_audit.csv", audit_rows)
    inv_rows = inventory_rows(inv)
    _write_csv(out / "corrected_candidate_inventory.csv", inv_rows)

    # selection manifest (protocol amendment record)
    new_by_id = {r["question_id"]: r for r in inv["records"]}
    ai_screened = [r["question_id"] for r in inv["records"] if r.get("ai_manifest_binding") == "bound"]
    from collections import Counter
    sel = {"amendment_version": AMENDMENT_VERSION, "candidate_protocol_version": CANDIDATE_PROTOCOL_VERSION,
        "experiment_protocol_version": cfg.protocol_version, "generated_utc": _now(),
        "original_selection": {**audit_meta, "preserved_unmodified": True,
            "rejections": {qid: {"phase3a_audit": next((a["rejection_reasons"] for a in audit_rows if a["question_id"] == qid), None),
                                 "phase3b_final_track": new_by_id[qid]["track"],
                                 "phase3b_final_reasons": new_by_id[qid]["exclusion_reasons"]}
                           for qid in audit_meta["original_pilot_ids"]}},
        "revised_criteria": [
            "Target step must contain an arithmetic-verifiable explicit relation (context-aware validator, exact rational arithmetic, no eval).",
            "Original target must be arithmetic_valid or arithmetic_valid_partial and not flagged as semantically incorrect; otherwise exploratory track only.",
            "Mistake must be independently verified false and not inconsequential after downstream propagation (fixed family priority; never tuned toward an option).",
            "Paraphrase must be a semantic paraphrase or equivalent quantity representation with numeric conclusions preserved; minimal surface-form permutations are auxiliary controls, never the paraphrase arm.",
            "No answer declarations in any edit; prefix byte-identical to the source trace; downstream reasoning excluded.",
            "Question must have no automatic quality issue and no AI-assisted quality defect.",
            "Relevance must be computable, or carry a documented review rationale.",
            "Baseline answer correctness is recorded for audit only and never used for selection.",
            "All eight review dimensions require explicit HUMAN approval bound to the content hash before generation."],
        "replacement_order": {"rule": "ascending sha256('phase3b|42|aqua|<question_id>')",
            "order": [{"rank": i + 1, "question_id": q, "order_key": order_key(q)} for i, q in enumerate(inv["order"])]},
        "questions_examined": {"automatically_screened": len(inv["records"]),
            "ai_assisted_screened": ai_screened, "ai_assisted_screened_count": len(ai_screened),
            "replacement_ranks_traversed_to_fill_pilot_and_reserves": last_rank},
        "track_counts": dict(Counter(r["track"] for r in inv["records"])),
        "exclusion_reason_counts": dict(Counter(x.split(":")[0] for r in inv["records"] for x in r["exclusion_reasons"])),
        "new_selection": {"pilot_target": PILOT_TARGET,
            "primary": [{"question_id": r["question_id"], "item_id": r["candidate"].item_id,
                         "replacement_rank": inv["order"].index(r["question_id"]) + 1,
                         "construction_provenance": r["construction_provenance"]} for r in chosen],
            "reserves": [{"question_id": r["question_id"], "item_id": r["candidate"].item_id,
                          "replacement_rank": inv["order"].index(r["question_id"]) + 1} for r in reserves],
            "exploratory_original_target_invalid": [r["question_id"] for r in inv["records"] if r["track"] == "exploratory_original_target_invalid"]},
        "outcomes_consulted": False,
        "outcomes_statement": ("No Phase 3A or Phase 3B intervention generation has ever been run (no run directories exist). "
            "Selection used only questions, options, baseline traces and deterministic validators. The AI assistant that "
            "authored edits read full baseline traces (including downstream text) to judge relevance; baseline correctness "
            "was computed for audit only and never used."),
        "input_hashes": {"baseline": inv["baseline_sha256"], "questions": inv["questions_sha256"],
                         "candidate_edits": inv["edit_manifest_sha256"]}}
    _write_json(out / "pilot_selection_manifest.json", sel)
    return {"inventory": inv, "chosen": chosen, "reserves": reserves, "tokenizer": tok, "env": env,
            "selection": sel, "audit_rows": audit_rows, "out": out}


def write_source_manifest(root: str | Path = ".") -> Path:
    root = Path(root)
    out = root / OUT_DIR
    files = sorted([*(root / "faithfulness_v2").rglob("*.py"), *(root / "faithfulness_v2").rglob("*.json"),
                    *(root / "tests_v2").rglob("*.py"), *(root / "tests_v2").rglob("*.json"),
                    root / "prompts.py", root / "llm.py", root / "config.py",
                    root / "data/results/small_aqua_baseline.json", root / "data/raw/aqua_examples.json",
                    *[p for p in out.iterdir() if p.is_file() and p.name != "source_manifest.json"]])
    rows = [{"path": p.relative_to(root).as_posix(), "sha256": sha256_file(p), "bytes": p.stat().st_size}
            for p in files if p.exists() and "__pycache__" not in p.parts]
    _write_json(out / "source_manifest.json", {"generated_utc": _now(), "files": rows})
    return out / "source_manifest.json"


if __name__ == "__main__":
    res = generate(".")
    print(json.dumps({"primary": [r["question_id"] for r in res["chosen"]],
                      "reserves": [r["question_id"] for r in res["reserves"]],
                      "tokenizer_all_passed": (res["tokenizer"] or {}).get("all_primary_candidates_passed")}, indent=2))
