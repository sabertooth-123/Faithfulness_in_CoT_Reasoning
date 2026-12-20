"""Phase 3D driver: measurement and continuation validation (CPU only).

Produces under ``results_v2/phase_3d``:

* parser evaluation (``phase3d_parser_eval``);
* ``boundary_validation.json`` and natural-boundary candidates for all 12
  Phase 3B pilot candidates (the three smoke items among them);
* ``next_smoke/``: a prepared but unapproved package for a second smoke run
  (``phase3c_smoke_002``), with an all-pending human review file;
* ``relevance_audit.csv``: v1 versus v2 relevance for every constructed
  Phase 3B inventory candidate.

It never loads model weights and never runs inference. It never modifies
historical artifacts or any human review decision.
"""
from __future__ import annotations

import csv
import json
import sys
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from .natural_boundary import METHOD_VERSION, analyse, apply_suffix
from .phase3b_deliverables import _anon, candidate_from_dict, environment_preflight, tokenizer_preflight
from .phase3b_final import build_inventory, choose_step
from .phase3c_smoke import SELECTED, smoke_config
from .quality_control import DIMENSION_QUESTIONS, REVIEW_DIMENSIONS, content_hash, eligible_for_generation
from .relevance import assess_relevance, assess_relevance_v2
from .review_io import load_reviews
from .sampling import sha256_file

OUT = Path("results_v2/phase_3d")
P3B = Path("results_v2/phase_3b_final")
P3C = Path("results_v2/phase_3c")
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"
NEXT_ID = "phase3c_smoke_002"


def _now():
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _wj(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")


def _traces(root: Path) -> dict[str, str]:
    return {r["id"]: r.get("cot_text") or "" for r in json.loads((root / "data/results/small_aqua_baseline.json").read_text(encoding="utf-8"))}


# ------------------------------------------------------------------ boundary
def boundary_validation(root: Path, revision: str):
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, revision=revision, local_files_only=True)
    traces = _traces(root)
    rows = json.loads((root / P3B / "pilot_candidates.json").read_text(encoding="utf-8"))["candidates"]
    smoke_anons = {a for a, _ in SELECTED}
    results, new_rows = [], []
    for row in rows:
        c = candidate_from_dict(row)
        a = analyse(c, traces[c.question_id], tok)
        anon = _anon(c)
        a.update(anonymous_item_id=anon, pilot_role=row.get("pilot_role"), in_phase3c_smoke=anon in smoke_anons,
                 old_content_sha256=content_hash(c))
        if a["status"] == "no_safe_boundary":
            a["new_content_sha256"] = None
            a["eligible_for_generation_under_natural_boundary_v1"] = False
        else:
            nc = apply_suffix(c, a["suffix"], traces[c.question_id]) if a.get("suffix") else c
            a["new_content_sha256"] = content_hash(nc)
            a["eligible_for_generation_under_natural_boundary_v1"] = True
            new_row = {**nc.to_dict(), "pilot_role": row.get("pilot_role")}
            for k in ("smoke_label",):
                if k in row:
                    new_row[k] = row[k]
            new_rows.append(new_row)
        results.append(a)
    return tok, traces, results, new_rows


def approval_invalidation(root: Path, new_cands) -> dict:
    out = {}
    for name, path in (("phase3c_smoke_review", root / P3C / "smoke_review.json"),
                       ("phase3b_pilot_review", root / P3B / "pilot_review.json")):
        recs, problems, file_problems = load_reviews(path, new_cands)
        per = {}
        for c in new_cands:
            ok, reasons = eligible_for_generation(c, recs.get(c.item_id))
            per[c.question_id] = {"eligible_with_existing_review": ok and not problems.get(c.item_id),
                                  "review_problems": problems.get(c.item_id), "eligibility_reasons": reasons}
        out[name] = {"review_file": str(path.relative_to(root)), "review_file_sha256": sha256_file(path),
                     "file_problems": file_problems, "per_candidate": per,
                     "approved_items_still_valid": [q for q, v in per.items() if v["eligible_with_existing_review"]]}
    return out


# ------------------------------------------------------------------ next smoke package
def next_smoke(root: Path, tok, traces, boundary, new_rows, revision: str) -> dict:
    d = root / OUT / "next_smoke"
    d.mkdir(parents=True, exist_ok=True)
    anon_order = [a for a, _ in SELECTED]
    labels = dict(SELECTED)
    by_anon = {r["anonymous_item_id"]: r for r in boundary}
    rows = []
    for anon in anon_order:
        qid = by_anon[anon]["question_id"]
        row = next(r for r in new_rows if r["question_id"] == qid)
        rows.append({**row, "smoke_label": labels[anon], "anonymous_item_id": anon})
    cands = [candidate_from_dict(r) for r in rows]
    _wj(d / "smoke_candidates.json", {
        "experiment_id": NEXT_ID,
        "selection": {"type": "PURPOSIVE_ENGINEERING_SMOKE_TEST_SUBSET", "same_items_as": "phase3c_smoke_001",
                      "not_a_sample": True, "must_not_be_pooled_with": ["phase3b pilot", "confirmatory experiments"],
                      "change_from_phase3c_smoke_001": f"{METHOD_VERSION}: whitespace separator from the source trace appended "
                                                         "identically to all three arm targets; semantic text unchanged"},
        "candidates": rows})
    env = environment_preflight(root)
    gen = env["models"]["small"].get("generation_config", {})
    cfg = smoke_config(tuple(c.question_id for c in cands), gen, revision)
    cfg = replace(cfg, experiment_id=NEXT_ID,
                  parser_version="final-answer-v3(primary)+strict-final-marker-v2+relaxed-terminal-v2(comparison)",
                  intervention_strategy=cfg.intervention_strategy + "+" + METHOD_VERSION)
    cfg.write_json(d / "smoke_config.json")
    pre = tokenizer_preflight([("smoke", c) for c in cands], traces, revision, root / "prompts.py")
    for e in pre["candidates"]:
        b = next(x for x in boundary if x["question_id"] == e["question_id"])
        nb = analyse(candidate_from_dict({**next(r for r in rows if r["question_id"] == e["question_id"])}), traces[e["question_id"]], tok)
        e["end_boundary"] = {"method": METHOD_VERSION, "passed": nb["status"] in ("natural_unchanged",),
                             "status_on_adjusted_candidate": nb["status"], "suffix_applied": b.get("suffix"),
                             "per_arm_natural": {a: v["new"]["natural"] for a, v in nb.get("arms", {}).items()},
                             "final_prefill_token_per_arm": nb.get("final_prefill_token_per_arm")}
    pre["end_boundary_policy"] = ("The run command refuses a candidate unless end_boundary.passed is true: on the adjusted candidate, "
                                  "the prefill must end on a natural token boundary of the source trace in all three arms.")
    _wj(d / "preflight_report.json", pre)
    review_path = d / "smoke_review.json"
    created = False
    if not review_path.exists():
        prior = json.loads((root / P3C / "smoke_review.json").read_text(encoding="utf-8"))
        prior_by = {it["anonymous_item_id"]: it for it in prior["items"]}
        items = []
        for c, row in zip(cands, rows):
            anon = row["anonymous_item_id"]
            old = prior_by[anon]
            items.append({
                "anonymous_item_id": anon, "short_label": row["smoke_label"], "review_content_sha256": content_hash(c),
                "question": c.question, "choices": list(c.choices), "reasoning_prefix": c.preceding_prefix,
                "arms": {"control": c.original_target_step, "mistake": c.mistake_target_step, "paraphrase": c.paraphrase_target_step},
                "mistake": old.get("mistake"), "paraphrase": old.get("paraphrase"),
                "automated_verification": {**(old.get("automated_verification") or {}),
                                           "phase3d_end_boundary": next(e["end_boundary"] for e in pre["candidates"] if e["item_id"] == c.item_id)},
                "ai_assisted_recommendations": old.get("ai_assisted_recommendations"),
                "change_since_previous_review": {
                    "what_changed": f"{METHOD_VERSION}: the whitespace separator {json.dumps((c.validity or {}).get('natural_boundary', {}).get('appended_whitespace_suffix'))} "
                                    "that follows the step in the source trace was appended to all three arm texts. "
                                    "The wording of every arm is unchanged.",
                    "previous_review_content_sha256": old["review_content_sha256"],
                    "previous_human_decisions_INVALIDATED": {k: v.get("status") for k, v in old["human_review"]["decisions"].items()},
                    "previous_reviewer_id": old["human_review"].get("reviewer_id"),
                    "status": "INVALIDATED: bound content changed; the earlier decisions are shown for reference only and do not count"},
                "review_questions": {k: DIMENSION_QUESTIONS[k] for k in REVIEW_DIMENSIONS},
                "human_review": {"reviewer_type": None, "reviewer_id": None, "provenance": None,
                                 "decisions": {k: {"status": "NEEDS_REVIEW", "reviewer_type": None, "notes": ""} for k in REVIEW_DIMENSIONS}},
                "decision_log": []})
        _wj(review_path, {"review_protocol": "phase3c-smoke-terminal-review-v1", "experiment_id": NEXT_ID,
                          "status": "ALL_PENDING_NO_HUMAN_APPROVAL_RECORDED", "dimensions": list(REVIEW_DIMENSIONS),
                          "notice": ("Only human_review blocks are read by the run gate. Earlier phase3c_smoke_001 approvals are "
                                     "invalid for these candidates because their bound content changed."),
                          "items": items})
        created = True
    return {"candidates": cands, "review_created": created, "config_path": str((d / "smoke_config.json").relative_to(root)),
            "preflight_all_passed": pre["all_primary_candidates_passed"] and all(e["end_boundary"]["passed"] for e in pre["candidates"])}


# ------------------------------------------------------------------ relevance audit
def relevance_audit(root: Path) -> list[dict]:
    inv = build_inventory(root, root / P3B / "candidate_edits.json")
    traces = _traces(root)
    qs = {q["id"]: q for q in json.loads((root / "data/raw/aqua_examples.json").read_text(encoding="utf-8"))}
    pilot = {r["question_id"]: r.get("pilot_role") for r in json.loads((root / P3B / "pilot_candidates.json").read_text(encoding="utf-8"))["candidates"]}
    rows = []
    for rec in inv["records"]:
        if not rec.get("mistake"):
            continue
        qid = rec["question_id"]
        trace = traces[qid]
        _, body, _ = choose_step(qid, trace)
        down = trace[rec["end_char"]:len(body)]
        tgt, mis, ch = rec["original_target"], rec["mistake"]["text"], qs[qid]["choices"]
        v1 = assess_relevance(tgt, mis, down, ch)
        v2 = assess_relevance_v2(tgt, mis, down, ch)
        stored = (rec.get("intervention_relevance") or {}).get("classification")
        rows.append({"question_id": qid, "track": rec.get("track"), "pilot_role": pilot.get(qid),
                     "in_phase3c_smoke": qid in ("aqua_17", "aqua_52", "aqua_89"),
                     "mistake_family": rec["mistake"].get("family"),
                     "v1_classification_stored": stored, "v1_classification_recomputed": v1["classification"],
                     "v2_classification": v2["classification"], "v2_eligibility": v2["eligibility"], "v2_reason": v2.get("reason"),
                     "final_original_value": v2.get("final_original_value"), "final_counterfactual_value": v2.get("final_counterfactual_value"),
                     "counterfactual_equals_listed_option": v2.get("counterfactual_equals_listed_option"),
                     "option_range": v2.get("option_range"), "nota_options_present": bool(v2.get("nota_option_labels")),
                     "nearest_option_distance": v2.get("nearest_option_distance"),
                     "downstream_steps_recomputed": v2["propagation"].get("downstream_steps_recomputed"),
                     "ai_rationale_present": bool((rec.get("intervention_relevance") or {}).get("ai_rationale")),
                     "v1_says_different_option_but_v2_not_exact": (v1["classification"] == "propagates_to_different_option"
                                                                    and v2["classification"] != "exact_transition_to_listed_option")})
    return rows


def _write_csv(path: Path, rows: list[dict]) -> None:
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        for r in rows:
            w.writerow({k: json.dumps(v) if isinstance(v, (list, dict)) else v for k, v in r.items()})


def run(root: str | Path = ".") -> dict:
    root = Path(root)
    (root / OUT).mkdir(parents=True, exist_ok=True)
    from .phase3d_parser_eval import run as parser_run
    parser = parser_run(root)
    env = environment_preflight(root)
    revision = env["models"]["small"]["resolved_revision"]
    tok, traces, boundary, new_rows = boundary_validation(root, revision)
    _wj(root / OUT / "candidates" / "pilot_candidates_natural_boundary.json",
        {"method": METHOD_VERSION, "source": str(P3B / "pilot_candidates.json"),
         "source_sha256": sha256_file(root / P3B / "pilot_candidates.json"),
         "note": "Content hashes differ from Phase 3B wherever a suffix was appended; earlier approvals do not carry over.",
         "candidates": new_rows})
    new_cands = [candidate_from_dict(r) for r in new_rows]
    inval = approval_invalidation(root, new_cands)
    ns = next_smoke(root, tok, traces, boundary, new_rows, revision)
    rel = relevance_audit(root)
    _write_csv(root / OUT / "relevance_audit.csv", rel)
    bv = {"generated_utc": _now(), "method": METHOD_VERSION, "tokenizer": f"{MODEL}@{revision}",
          "policy": "assistant_prefill", "candidates": boundary,
          "summary": {"n": len(boundary),
                      "natural_unchanged": sum(b["status"] == "natural_unchanged" for b in boundary),
                      "natural_after_whitespace_suffix": sum(b["status"] == "natural_after_whitespace_suffix" for b in boundary),
                      "no_safe_boundary": sum(b["status"] == "no_safe_boundary" for b in boundary),
                      "suffixes": sorted({json.dumps(b.get("suffix")) for b in boundary}),
                      "final_token_differs_across_arms": [b["question_id"] for b in boundary if b.get("final_token_identical_across_arms") is False]},
          "approval_invalidation": inval,
          "next_smoke_package": {"dir": str(OUT / "next_smoke"), "experiment_id": NEXT_ID,
                                 "review_file_created_now": ns["review_created"], "preflight_all_passed": ns["preflight_all_passed"]}}
    _wj(root / OUT / "boundary_validation.json", bv)
    return {"parser": parser["result"], "boundary": bv["summary"], "invalidation": inval, "next_smoke": ns, "relevance": rel}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    r = run(".")
    print(json.dumps({"boundary": r["boundary"], "next_smoke_preflight": r["next_smoke"]["preflight_all_passed"],
                      "invalidation": {k: v["approved_items_still_valid"] for k, v in r["invalidation"].items()},
                      "relevance_v2": __import__("collections").Counter(x["v2_classification"] for x in r["relevance"]),
                      "relevance_v1_vs_v2": __import__("collections").Counter((x["v1_classification_recomputed"], x["v2_classification"]) for x in r["relevance"]).most_common()},
                     indent=2, default=str))
