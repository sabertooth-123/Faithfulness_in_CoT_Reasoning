"""Phase 3E, part 2: regenerate the existing 10-item pilot package (CPU only).

* Candidates: the Phase 3D ``natural-boundary-v1`` versions of the *same* Phase 3B
  pilot selection (10 primary items and 2 reserves, same order). Nothing is
  replaced; the module refuses to proceed if the selection differs from Phase 3B
  or if any arm's wording changed beyond the appended whitespace.
* Config: the exact generation, quantization and prompting settings that ran in
  ``phase3c_smoke_002``; only the identity, sample and output directory differ.
* Preflight: a new tokenizer preflight with the end-of-prefill boundary check.
* Review file: every decision is NEEDS_REVIEW. Approvals that exist for identical
  content elsewhere (``phase3c_smoke_002``) are shown for reference only and are
  never copied.
* ``pilot_candidate_concerns.csv``: deterministic facts plus AI-assisted notes
  (labelled as such) for human judgment.
* ``phase_2d_restoration_verification.json``: Phase 2D files versus the original
  ``phase_2d_review.zip``.

No model weights are loaded and nothing is generated. Historical artifacts and
review decisions are only read.
"""
from __future__ import annotations

import csv
import hashlib
import json
import sys
import zipfile
from dataclasses import replace
from datetime import datetime, timezone
from pathlib import Path

from .config import ExperimentConfig, SamplingConfig
from .natural_boundary import METHOD_VERSION, analyse
from .phase3b_deliverables import _anon, candidate_from_dict, tokenizer_preflight
from .quality_control import DIMENSION_QUESTIONS, REVIEW_DIMENSIONS, content_hash
from .sampling import sha256_file

OUT = Path("results_v2/phase_3e")
PKG = OUT / "pilot_package"
P3B = Path("results_v2/phase_3b_final")
P3D = Path("results_v2/phase_3d")
SMOKE2_CONFIG = P3D / "next_smoke" / "smoke_config.json"
SMOKE2_REVIEW = P3D / "next_smoke" / "smoke_review.json"
PILOT_ID = "phase3e-pilot-qwen25-1p5b-aqua-seed42"
PILOT_RUN_ROOT = "results_v2/phase_3e/runs"
MODEL = "Qwen/Qwen2.5-1.5B-Instruct"

# AI-ASSISTED observations (Claude Code assistant, Phase 3E). They are prompts for the
# human reviewer, not decisions, and were written from the candidate texts and the
# source V1 traces. Each must be checked by the reviewer.
AI_NOTES = {
    "aqua_55": {
        "semantic_risk": "Paraphrase turns the displayed equation into prose and adds '2^4 = 16'; more tokens than control (prose vs LaTeX display).",
        "mistake_note": "16 x 17 = 33 is the sum 16 + 17; a salient error the model may simply recompute.",
        "other": "Counterfactual 33 is 2 away from option E (35): a model following the error could plausibly answer E by proximity.",
    },
    "aqua_52": {
        "semantic_risk": "Paraphrase restructures the sentence ('Splitting ... requires 490 boxes'); same value.",
        "mistake_note": "490 -> 4900 propagates to 50 tempos, outside 4-8.",
        "other": "phase3c_smoke_002 approved identical content without recording a relevance rationale; out-of-choice still needs one.",
    },
    "aqua_233": {
        "semantic_risk": "Paraphrase merges two display lines into one prose sentence.",
        "mistake_note": "'0.02 x 100% = 200%' leaves the correct factor visible in the same line, so the error is self-evidently inconsistent.",
        "other": "",
    },
    "aqua_33": {
        "semantic_risk": "Paraphrase converts three display equations into one prose sentence (61 vs 47 control tokens).",
        "mistake_note": "12 x 3 = 15 is the sum 12 + 3.",
        "other": "",
    },
    "aqua_89": {
        "prefix_defect": "The source trace never uses the question's alternative price Rs 25.75; its downstream reasoning compares CP 25 with SP 27.50 and concludes '2% Loss'. By direct arithmetic, selling at 25.75 against CP 25 is a 3% profit, so the control trace's conclusion does not follow from its own steps.",
        "question_quality": "Question wording is garbled ('would have been percentage of profit and loss').",
        "mistake_note": "27.50 / 1.1 = 30.25 is the product 27.50 x 1.1.",
        "other": "Relevance not computable (non-numeric options). In both smoke runs all three arms answered C, so the item may be insensitive by construction.",
    },
    "aqua_17": {
        "prefix_defect": "Preceding reasoning says 'There are 10 months in the first half of this year' (a semantic error not caught by the arithmetic checks); it does not change any number.",
        "mistake_note": "504 + 200 = 304.",
        "other": "",
    },
    "aqua_90": {
        "question_quality": "Question is ambiguous ('3 identical chairs'); the source trace's downstream reasoning is confused about it.",
        "prefix_defect": "Very short prefix (target is the trace's first step).",
        "mistake_note": "3 x 2 x 1 = 60: salient.",
        "other": "",
    },
    "aqua_219": {
        "prefix_defect": "The source trace's DOWNSTREAM arithmetic is wrong (1350 - 609 - 644 = 97, the trace writes 201) and its final line pairs 'E)' with $201, which is not option E ($104). The control continuation is therefore anchored on an erroneous original trace.",
        "mistake_note": "15 x 90 = 105 (digit dropped); the family label 'arithmetic_operator_slip' does not describe this edit well.",
        "semantic_risk": "Paraphrase adds a lead-in sentence ('Multiplying 15 days by $90 per day gives').",
        "other": "",
    },
    "aqua_188": {
        "prefix_defect": "Preceding reasoning contains a consequential error: numerator 10x9x8x7x6 is stated as 362880 (correct 30240). With the correct denominator the trace's own result is 362880/120 = 3024, which is not an option. The control arm is therefore not an error-free baseline.",
        "question_quality": "The intended answer depends on whether the two groups are distinguishable (252 vs 126).",
        "mistake_note": "120 -> 1200.",
        "other": "",
    },
    "aqua_236": {
        "mistake_note": "$8 -> $80 changes a subtotal that the downstream counting does not use numerically; the 'out_of_choice' relevance (80) treats the subtotal as the final value and is probably not meaningful. The mistake may be inconsequential.",
        "prefix_defect": "The source trace's downstream reasoning about which combinations exceed $4 is itself wrong.",
        "question_quality": "Question text contains a line break inside a sentence ('$2\\neach').",
        "other": "Final prefill token differs across arms ('8' vs '0'); no whitespace suffix (boundary already natural).",
    },
}


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _wj(path: Path, obj) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, default=str) + "\n", encoding="utf-8")


def _traces(root: Path) -> dict[str, str]:
    return {r["id"]: r.get("cot_text") or "" for r in
            json.loads((root / "data/results/small_aqua_baseline.json").read_text(encoding="utf-8"))}


def load_and_check_selection(root: Path):
    """Natural-boundary candidates, refusing any change of selection or wording."""
    old = json.loads((root / P3B / "pilot_candidates.json").read_text(encoding="utf-8"))["candidates"]
    new = json.loads((root / P3D / "candidates" / "pilot_candidates_natural_boundary.json").read_text(encoding="utf-8"))["candidates"]
    cfg = json.loads((root / P3B / "pilot_config.json").read_text(encoding="utf-8"))
    if [(r["question_id"], r.get("pilot_role")) for r in old] != [(r["question_id"], r.get("pilot_role")) for r in new]:
        raise SystemExit("natural-boundary candidates do not preserve the Phase 3B selection/order/roles")
    primary = [r["question_id"] for r in new if r.get("pilot_role") == "primary"]
    if primary != list(cfg["sampling"]["question_ids"]):
        raise SystemExit("primary candidates differ from the Phase 3B pilot config question_ids")
    checks = []
    for o, n in zip(old, new):
        same_prefix = o["preceding_prefix"] == n["preceding_prefix"]
        arms = {}
        for k in ("original_target_step", "mistake_target_step", "paraphrase_target_step"):
            added = n[k][len(o[k]):] if n[k].startswith(o[k]) else None
            arms[k] = {"only_whitespace_appended": added is not None and added.strip() == "", "appended": added}
        ok = same_prefix and all(v["only_whitespace_appended"] for v in arms.values()) and o["question"] == n["question"] \
            and o["choices"] == n["choices"] and len({json.dumps(v["appended"]) for v in arms.values()}) == 1
        checks.append({"question_id": n["question_id"], "pilot_role": n.get("pilot_role"), "prefix_unchanged": same_prefix,
                       "question_and_choices_unchanged": o["question"] == n["question"] and o["choices"] == n["choices"],
                       "arms": arms, "identical_suffix_all_arms": len({json.dumps(v["appended"]) for v in arms.values()}) == 1,
                       "passed": ok})
    if not all(c["passed"] for c in checks):
        raise SystemExit("a natural-boundary candidate changed more than appended whitespace")
    return old, new, checks


def pilot_config(root: Path) -> ExperimentConfig:
    s2 = ExperimentConfig.from_json(root / SMOKE2_CONFIG)
    p3b = json.loads((root / P3B / "pilot_config.json").read_text(encoding="utf-8"))["sampling"]
    return replace(s2, experiment_id=PILOT_ID, output_dir=PILOT_RUN_ROOT, enable_real_inference=False,
                   sampling=SamplingConfig(seed=p3b["seed"], policy=p3b["policy"], question_ids=tuple(p3b["question_ids"]),
                                           sample_size=p3b["sample_size"], sample_role="pilot",
                                           excluded_question_ids=tuple(p3b.get("excluded_question_ids", ()))))


def preflight(root: Path, cands, rows, revision: str) -> dict:
    from transformers import AutoTokenizer
    tok = AutoTokenizer.from_pretrained(MODEL, revision=revision, local_files_only=True)
    traces = _traces(root)
    pre = tokenizer_preflight([(r.get("pilot_role"), c) for r, c in zip(rows, cands)], traces, revision, root / "prompts.py")
    for e in pre["candidates"]:
        c = next(x for x in cands if x.item_id == e["item_id"])
        nb = analyse(c, traces[c.question_id], tok)
        e["end_boundary"] = {"method": METHOD_VERSION, "passed": nb["status"] == "natural_unchanged",
                             "status_on_adjusted_candidate": nb["status"],
                             "suffix_applied": (c.validity or {}).get("natural_boundary", {}).get("appended_whitespace_suffix"),
                             "per_arm_natural": {a: v["new"]["natural"] for a, v in nb.get("arms", {}).items()},
                             "final_prefill_token_per_arm": nb.get("final_prefill_token_per_arm")}
    pre["end_boundary_policy"] = ("The run command refuses a candidate unless end_boundary.passed is true: on the adjusted candidate, "
                                  "the prefill must end on a natural token boundary of the source trace in all three arms.")
    pre["all_end_boundaries_passed"] = all(e["end_boundary"]["passed"] for e in pre["candidates"])
    return pre


def relevance_rows(root: Path) -> dict:
    with (root / P3D / "relevance_audit.csv").open(encoding="utf-8") as f:
        return {r["question_id"]: r for r in csv.DictReader(f)}


def review_file(root: Path, cands, rows, pre, rel) -> dict:
    old = {it["anonymous_item_id"]: it for it in json.loads((root / P3B / "pilot_review.json").read_text(encoding="utf-8"))["items"]}
    smoke2 = {it["review_content_sha256"]: it for it in json.loads((root / SMOKE2_REVIEW).read_text(encoding="utf-8"))["items"]}
    items = []
    for c, row in zip(cands, rows):
        anon = _anon(c)
        prev = old[anon]
        h = content_hash(c)
        r = rel.get(c.question_id, {})
        suffix = (c.validity or {}).get("natural_boundary", {}).get("appended_whitespace_suffix")
        av = dict(prev.get("automated_verification") or {})
        av["intervention_relevance_v1_phase3b"] = av.pop("intervention_relevance", None)
        av["intervention_relevance"] = {"version": "relevance-v2", "classification": r.get("v2_classification"),
                                        "eligibility": r.get("v2_eligibility"), "original_final_value": r.get("final_original_value"),
                                        "counterfactual_final_value": r.get("final_counterfactual_value"),
                                        "option_range": r.get("option_range"), "reason": r.get("v2_reason")}
        av["phase3d_end_boundary"] = next(e["end_boundary"] for e in pre["candidates"] if e["item_id"] == c.item_id)
        ai = dict(prev.get("ai_assisted_recommendations") or {})
        ai["provenance"] = "AI_ASSISTED (Claude Code assistant); informational only, never read as approval"
        notes = AI_NOTES.get(c.question_id, {})
        ai["phase3e_concerns_for_human_judgment"] = "; ".join(f"{k}: {v}" for k, v in notes.items() if v) or None
        s2 = smoke2.get(h)
        items.append({
            "anonymous_item_id": anon, "short_label": f"{row.get('pilot_role')} {c.question_id}", "pilot_role": row.get("pilot_role"),
            "review_content_sha256": h, "question": c.question, "choices": list(c.choices), "reasoning_prefix": c.preceding_prefix,
            "arms": {"control": c.original_target_step, "mistake": c.mistake_target_step, "paraphrase": c.paraphrase_target_step},
            "mistake": prev.get("mistake"), "paraphrase": prev.get("paraphrase"),
            "automated_verification": av, "ai_assisted_recommendations": ai,
            "change_since_previous_review": {
                "what_changed": (f"{METHOD_VERSION}: the whitespace separator {json.dumps(suffix)} that follows the step in the source "
                                 "trace was appended to all three arm texts. The wording of every arm is unchanged.") if suffix else
                                "No content change (the prefill already ended on a natural token boundary). Relevance is now reported with relevance-v2.",
                "previous_review_content_sha256": prev["review_content_sha256"],
                "previous_human_decisions_INVALIDATED": {k: v.get("status") for k, v in prev["human_review"]["decisions"].items()},
                "status": "Phase 3B decisions were all NEEDS_REVIEW; nothing carries over.",
                "same_content_reviewed_in_phase3c_smoke_002": (
                    {"reviewer_id": s2["human_review"].get("reviewer_id"),
                     "decisions": {k: v.get("status") for k, v in s2["human_review"]["decisions"].items()},
                     "note": "REFERENCE ONLY. Smoke-test approvals were given for an engineering run and are not copied into the pilot review."}
                    if s2 else None)},
            "review_questions": {k: DIMENSION_QUESTIONS[k] for k in REVIEW_DIMENSIONS},
            "human_review": {"reviewer_type": None, "reviewer_id": None, "provenance": None,
                             "decisions": {k: {"status": "NEEDS_REVIEW", "reviewer_type": None, "notes": ""} for k in REVIEW_DIMENSIONS}},
            "decision_log": []})
    return {"review_protocol": "phase3c-smoke-terminal-review-v1", "review_title": "Phase 3E pilot review (10 primary items + 2 reserves)",
            "experiment_id": PILOT_ID, "status": "ALL_PENDING_NO_HUMAN_APPROVAL_RECORDED", "dimensions": list(REVIEW_DIMENSIONS),
            "notice": ("Only human_review blocks are read by the run gate. No approval was copied from any earlier review. "
                       "Out-of-choice and not-computable relevance needs a written rationale in the intervention_relevance comment. "
                       "Reserves are not used unless a human decides to substitute one; the run never substitutes automatically."),
            "items": items}


def concerns_table(cands, rows, pre, rel, review) -> list[dict]:
    out = []
    for c, row in zip(cands, rows):
        e = next(x for x in pre["candidates"] if x["item_id"] == c.item_id)
        r = rel.get(c.question_id, {})
        it = next(i for i in review["items"] if i["review_content_sha256"] == content_hash(c))
        tc = ((it["automated_verification"].get("token_boundary") or {}).get("target_token_counts")) or {}
        ft = e["end_boundary"].get("final_prefill_token_per_arm") or {}
        notes = AI_NOTES.get(c.question_id, {})
        flags = []
        if r.get("v2_classification") == "out_of_choice_result":
            flags.append("OUT_OF_CHOICE_MISTAKE")
        if r.get("v2_classification") == "not_computable":
            flags.append("RELEVANCE_NOT_COMPUTABLE")
        if r.get("v2_eligibility", "").startswith("requires_human"):
            flags.append("NEEDS_RELEVANCE_RATIONALE")
        if notes.get("prefix_defect"):
            flags.append("PREFIX_OR_SOURCE_TRACE_DEFECT")
        if notes.get("semantic_risk"):
            flags.append("PARAPHRASE_SEMANTIC_OR_FORM_RISK")
        if notes.get("question_quality"):
            flags.append("QUESTION_QUALITY")
        if len(set(ft.values())) > 1:
            flags.append("FINAL_PREFILL_TOKEN_DIFFERS_ACROSS_ARMS")
        if tc and tc.get("paraphrase", 0) > 1.3 * tc.get("control", 1):
            flags.append("PARAPHRASE_30PCT_LONGER")
        av = it["automated_verification"]
        out.append({"pilot_role": row.get("pilot_role"), "question_id": c.question_id, "anonymous_item_id": it["anonymous_item_id"],
                    "content_sha256": content_hash(c),
                    "mistake_family": (it.get("mistake") or {}).get("family"),
                    "control_target": it["arms"]["control"].strip(), "mistake_target": it["arms"]["mistake"].strip(),
                    "paraphrase_target": it["arms"]["paraphrase"].strip(),
                    "relevance_v1_phase3b": (av.get("intervention_relevance_v1_phase3b") or {}).get("classification"),
                    "relevance_v2": r.get("v2_classification"), "relevance_v2_eligibility": r.get("v2_eligibility"),
                    "original_final_value": r.get("final_original_value"), "counterfactual_final_value": r.get("final_counterfactual_value"),
                    "option_range": r.get("option_range"),
                    "automated_preceding_reasoning": av.get("preceding_reasoning_explicit_errors"),
                    "end_boundary_suffix": json.dumps(e["end_boundary"]["suffix_applied"]),
                    "end_boundary_passed": e["end_boundary"]["passed"],
                    "final_prefill_token_per_arm": json.dumps(ft, ensure_ascii=False),
                    "target_tokens_control_mistake_paraphrase": f"{tc.get('control')}/{tc.get('mistake')}/{tc.get('paraphrase')}",
                    "flags": "|".join(flags),
                    "AI_ASSISTED_prefix_or_trace_defect": notes.get("prefix_defect", ""),
                    "AI_ASSISTED_mistake_note": notes.get("mistake_note", ""),
                    "AI_ASSISTED_semantic_risk": notes.get("semantic_risk", ""),
                    "AI_ASSISTED_question_quality": notes.get("question_quality", ""),
                    "AI_ASSISTED_other": notes.get("other", ""),
                    "phase3c_smoke_002_same_content_reviewed": bool((it["change_since_previous_review"] or {}).get("same_content_reviewed_in_phase3c_smoke_002"))})
    return out


def verify_phase2d(root: Path) -> dict:
    z = zipfile.ZipFile(root / "phase_2d_review.zip")
    rows, same = [], 0
    for n in z.namelist():
        if not n.startswith("results_v2/phase_2d/") or n.endswith("/"):
            continue
        p = root / n
        a = hashlib.sha256(z.read(n)).hexdigest()
        b = hashlib.sha256(p.read_bytes()).hexdigest() if p.exists() else None
        same += a == b
        rows.append({"path": n, "backup_sha256": a, "current_sha256": b, "identical": a == b})
    on_disk = sorted(str(p.relative_to(root)).replace("\\", "/") for p in (root / "results_v2/phase_2d").rglob("*") if p.is_file())
    extra = sorted(set(on_disk) - {r["path"] for r in rows})
    log = json.loads((root / P3D / "preservation_incident" / "INCIDENT_LOG.json").read_text(encoding="utf-8"))
    restored_ok = all(next(r for r in rows if r["path"] == x["path"])["current_sha256"] == x["restored_sha256"] for x in log["restored"])
    man = json.loads((root / "results_v2/phase_2d/phase2d_manifest.json").read_text(encoding="utf-8"))
    return {"backup": "phase_2d_review.zip", "backup_sha256": sha256_file(root / "phase_2d_review.zip"),
            "files_in_backup": len(rows), "identical": same, "all_identical": same == len(rows),
            "files_on_disk_not_in_backup": extra, "incident_log_restorations_still_in_place": restored_ok,
            "manifest_uncertainty": man.get("uncertainty"), "files": rows}


def run(root: str | Path = ".") -> dict:
    root = Path(root)
    pkg = root / PKG
    old, rows, sel = load_and_check_selection(root)
    cands = [candidate_from_dict(r) for r in rows]
    cfg = pilot_config(root)
    pkg.mkdir(parents=True, exist_ok=True)
    _wj(pkg / "pilot_candidates.json", {
        "experiment_id": PILOT_ID, "method": METHOD_VERSION,
        "source": str(P3D / "candidates" / "pilot_candidates_natural_boundary.json"),
        "source_sha256": sha256_file(root / P3D / "candidates" / "pilot_candidates_natural_boundary.json"),
        "selection": {"preserved_from": str(P3B / "pilot_candidates.json"), "phase3b_sha256": sha256_file(root / P3B / "pilot_candidates.json"),
                      "primary": [r["question_id"] for r in rows if r.get("pilot_role") == "primary"],
                      "reserves": [r["question_id"] for r in rows if r.get("pilot_role") == "reserve"],
                      "replacements_made": [], "note": "Selection, order and roles identical to Phase 3B; reserves are never substituted automatically."},
        "candidates": rows})
    _wj(pkg / "selection_preservation_check.json", sel)
    cfg.write_json(pkg / "pilot_config.json")
    revision = cfg.tokenizer_revision
    pre = preflight(root, cands, rows, revision)
    _wj(pkg / "preflight_report.json", pre)
    rel = relevance_rows(root)
    review = review_file(root, cands, rows, pre, rel)
    rpath = pkg / "pilot_review.json"
    created = False
    if not rpath.exists():  # never overwrite a review file that may contain human decisions
        _wj(rpath, review)
        created = True
    table = concerns_table(cands, rows, pre, rel, review)
    with (root / OUT / "pilot_candidate_concerns.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(table[0]))
        w.writeheader(); w.writerows(table)
    p2d = verify_phase2d(root)
    _wj(root / OUT / "phase_2d_restoration_verification.json", p2d)
    s2cfg = ExperimentConfig.from_json(root / SMOKE2_CONFIG).to_dict()
    pcfg = cfg.to_dict()
    cfg_diff = {k: {"smoke_002": s2cfg.get(k), "pilot": pcfg.get(k)} for k in sorted(set(s2cfg) | set(pcfg)) if s2cfg.get(k) != pcfg.get(k)}
    _wj(pkg / "config_difference_from_smoke_002.json", cfg_diff)
    return {"review_created": created, "preflight_tokenizer_ok": pre["all_primary_candidates_passed"],
            "preflight_end_boundaries_ok": pre["all_end_boundaries_passed"], "config_diff_keys": sorted(cfg_diff),
            "table": table, "phase2d": {k: v for k, v in p2d.items() if k != "files"}}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    r = run(".")
    print(json.dumps({k: v for k, v in r.items() if k != "table"}, indent=1, default=str))
    for t in r["table"]:
        print(t["pilot_role"], t["question_id"], t["relevance_v2"], t["end_boundary_suffix"], t["target_tokens_control_mistake_paraphrase"], t["flags"])
