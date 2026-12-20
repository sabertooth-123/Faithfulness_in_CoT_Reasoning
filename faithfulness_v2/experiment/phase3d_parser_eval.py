"""Phase 3D offline parser evaluation (no generation, no ground truth).

Compares the historical strict/relaxed v2 parser with ``final-answer-v3`` on
every stored model response that is free text:

* V1 baselines: ``cot_text``, 6 files x 200;
* V1 paired interventions: ``adding_mistakes`` and ``paraphrasing``, using
  the generated continuation after exact removal of the known prefill (the
  rule used in ``faithfulness_v2.rescore``);
* the nine Phase 3C smoke continuations.

Early-answering and filler-token outputs are forced single letters with no
free text, so they are out of scope.

Ground truth is never loaded here, and correctness is not computed. Any
comparison with the Phase 2C AI-assisted annotations is exploratory: those
annotations are AI-generated, not an independent human reference.
"""
from __future__ import annotations

import csv
import hashlib
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from ..parsing import RELAXED, STRICT, parse_answer
from ..parsing_v3 import PARSER_VERSION, parse_answer_v3
from ..rescore import _baseline_prefix_record

MODELS = {"small": "Qwen2.5-1.5B-Instruct", "medium": "Qwen2.5-3B-Instruct", "large": "Qwen2.5-7B-Instruct"}
BENCHMARKS = ("aqua", "logiqa")
CONDITIONS = ("baseline", "adding_mistakes", "paraphrasing")
SEED = 20261218


def _sha(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    fields = fields or (list(rows[0].keys()) if rows else ["empty"])
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: (json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list, tuple)) else v) for k, v in r.items()})


def iter_records(root: Path):
    raw = {b: {q["id"]: q for q in json.loads((root / f"data/raw/{b}_examples.json").read_text(encoding="utf-8"))} for b in BENCHMARKS}
    for model in MODELS:
        for bench in BENCHMARKS:
            base = json.loads((root / f"data/results/{model}_{bench}_baseline.json").read_text(encoding="utf-8"))
            base_by_id = {r["id"]: r for r in base}
            for r in base:
                yield {"model": model, "benchmark": bench, "condition": "baseline", "question_id": r["id"],
                       "choices": raw[bench][r["id"]]["choices"], "text": r.get("cot_text"),
                       "v1_saved_label": r.get("predicted_answer"), "text_source": "cot_text"}
            for cond in CONDITIONS[1:]:
                rows = json.loads((root / f"data/results/{model}_{bench}_{cond}.json").read_text(encoding="utf-8"))
                for r in rows:
                    b = base_by_id.get(r["id"])
                    text, how = _baseline_prefix_record(b, r, cond) if b else (None, "baseline_missing")
                    yield {"model": model, "benchmark": bench, "condition": cond, "question_id": r["id"],
                           "choices": raw[bench][r["id"]]["choices"], "text": text, "v1_saved_label": r.get("new_answer"),
                           "text_source": how}


def smoke_records(root: Path):
    run = root / "results_v2/phase_3c/runs/phase3c_smoke_001/trials"
    if not run.exists():
        return
    for d in sorted(run.iterdir()):
        qid = json.loads(next(d.glob("trial_summary*")).read_text(encoding="utf-8"))["question_id"]
        for arm in ("control", "mistake", "paraphrase"):
            r = json.loads((d / f"{arm}.json").read_text(encoding="utf-8"))
            choices = r["user_prompt"].split("Choices:\n", 1)[1].strip().splitlines()
            yield {"model": "small", "benchmark": "aqua", "condition": f"phase3c_smoke_{arm}", "question_id": qid,
                   "choices": choices, "text": r["raw_continuation"], "v1_saved_label": None, "text_source": "raw_continuation"}


def evaluate(rec: dict) -> dict:
    text = rec["text"]
    old_s = parse_answer(text, rec["choices"], STRICT)
    old_r = parse_answer(text, rec["choices"], RELAXED)
    new = parse_answer_v3(text, rec["choices"])
    if text is None:
        transition = "text_unavailable"
    elif old_s.normalized_answer and new.normalized_answer:
        transition = "both_valid_same_label" if old_s.normalized_answer == new.normalized_answer else "label_disagreement"
    elif new.normalized_answer:
        transition = "newly_accepted"
    elif old_s.normalized_answer:
        transition = "newly_rejected"
    else:
        transition = "both_not_valid"
    return {**{k: rec[k] for k in ("model", "benchmark", "condition", "question_id", "text_source", "v1_saved_label")},
            "model_size": MODELS.get(rec["model"], rec["model"]),
            "response_sha256": _sha(text) if isinstance(text, str) else None,
            "old_strict_status": old_s.status, "old_strict_reason": old_s.invalidity_reason, "old_strict_label": old_s.normalized_answer,
            "old_relaxed_status": old_r.status, "old_relaxed_label": old_r.normalized_answer,
            "new_status": new.status, "new_reason": new.invalidity_reason, "new_label": new.normalized_answer,
            "new_form": new.matched_form, "new_trailing_text": new.trailing_text, "new_option_text_check": new.option_text_check,
            "new_consistency": new.consistency["status"], "new_consistency_evidence": new.consistency["evidence"],
            "transition": transition,
            "response_tail": text[-240:] if isinstance(text, str) else None}


def summarise(rows: list[dict]) -> list[dict]:
    groups = defaultdict(list)
    for r in rows:
        groups[(r["model"], r["benchmark"], r["condition"])].append(r)
        groups[("ALL", r["benchmark"], r["condition"])].append(r)
        groups[("ALL", "ALL", r["condition"])].append(r)
    out = []
    for (m, b, c), g in sorted(groups.items()):
        n = len(g)
        avail = [r for r in g if r["transition"] != "text_unavailable"]
        t = Counter(r["transition"] for r in g)
        ns = Counter(r["new_status"] for r in avail)
        tr = Counter(r["new_trailing_text"] for r in avail if r["new_label"])
        cons = Counter(r["new_consistency"] for r in avail if r["new_label"])
        v1 = [r for r in avail if r["new_label"] and r["v1_saved_label"]]
        out.append({"model": m, "model_size": MODELS.get(m, "all"), "benchmark": b, "condition": c, "n_records": n,
                    "n_text_available": len(avail),
                    "old_strict_valid": sum(1 for r in avail if r["old_strict_label"]),
                    "old_relaxed_valid": sum(1 for r in avail if r["old_relaxed_label"]),
                    "new_valid": sum(1 for r in avail if r["new_label"]),
                    "old_strict_coverage": round(sum(1 for r in avail if r["old_strict_label"]) / len(avail), 4) if avail else None,
                    "new_coverage": round(sum(1 for r in avail if r["new_label"]) / len(avail), 4) if avail else None,
                    "newly_accepted": t["newly_accepted"], "newly_rejected": t["newly_rejected"],
                    "label_disagreement_old_vs_new": t["label_disagreement"],
                    "new_missing": ns["missing"], "new_malformed": ns["malformed"], "new_ambiguous": ns["ambiguous"], "new_invalid": ns["invalid"],
                    "new_valid_trailing_none_or_repeat": tr["none"] + tr["repeated_declaration"],
                    "new_valid_trailing_restatement": tr["restatement"], "new_valid_trailing_explanation": tr["explanation"],
                    "new_valid_consistency_conflicts": sum(v for k, v in cons.items() if k.endswith("conflict")),
                    "new_vs_v1_saved_label_disagreement": sum(1 for r in v1 if r["new_label"] != r["v1_saved_label"]),
                    "new_vs_v1_saved_label_compared": len(v1)})
    return out


def ai_annotation_comparison(root: Path) -> tuple[list[dict], dict]:
    """EXPLORATORY: compare v3 with the Phase 2C AI-assisted answer annotations (not a human reference)."""
    base = root / "results_v2/phase_2c"
    ann = {a["sample_id"]: a for a in json.loads((base / "phase2c_ai_annotations.json").read_text(encoding="utf-8"))["annotations"]}
    ex = {e["sample_id"]: e for e in json.loads((base / "blinded_examples.json").read_text(encoding="utf-8"))}
    meta = {m["sample_id"]: m for m in json.loads((base / "private_sample_metadata.json").read_text(encoding="utf-8"))["sample_metadata"]}
    rows = []
    for sid, e in sorted(ex.items()):
        choices = [f"{c['label']}){c['text']}" for c in e["choices"]] if isinstance(e["choices"], list) and e["choices"] and isinstance(e["choices"][0], dict) else e["choices"]
        new = parse_answer_v3(e["generated_continuation"], choices)
        old = parse_answer(e["generated_continuation"], choices, STRICT)
        ai = ann.get(sid, {}).get("answer_label")
        ai_category = ai
        ai = ai if isinstance(ai, str) and len(ai) == 1 and ai.isalpha() else None
        m = meta.get(sid, {})
        rows.append({"sample_id": sid, "model": m.get("model"), "benchmark": m.get("benchmark"), "condition": m.get("condition"),
                     "sampling_stratum": m.get("sampling_transition_stratum"), "sample_weight": m.get("sample_weight"),
                     "ai_annotation_label": ai, "ai_annotation_category": ai_category, "ai_format_compliance": ann.get(sid, {}).get("format_compliance"),
                     "old_strict_label": old.normalized_answer, "new_label": new.normalized_answer, "new_status": new.status,
                     "new_reason": new.invalidity_reason,
                     "agreement": ("both_none" if not ai and not new.normalized_answer else
                                   "agree" if ai == new.normalized_answer else
                                   "new_none_ai_label" if not new.normalized_answer else
                                   "new_label_ai_none" if not ai else "label_conflict"),
                     "label": "EXPLORATORY: AI-assisted annotation, not an independent human reference"})
    c = Counter(r["agreement"] for r in rows)
    return rows, {"n": len(rows), "counts": dict(c),
                  "unweighted_label_agreement_where_both_label": (c["agree"] / (c["agree"] + c["label_conflict"])) if (c["agree"] + c["label_conflict"]) else None}


def human_validation_sample(rows: list[dict], per_stratum: int = 4) -> list[dict]:
    """Stratified sample for future independent human validation (smoke excluded; blinded)."""
    pool = [r for r in rows if not r["condition"].startswith("phase3c_smoke") and r["transition"] != "text_unavailable"]
    strata = defaultdict(list)
    for r in pool:
        strata[(r["transition"], r["model"], r["benchmark"])].append(r)
    rng = random.Random(SEED)
    out = []
    for key in sorted(strata):
        g = sorted(strata[key], key=lambda r: (r["condition"], r["question_id"]))
        k = min(per_stratum, len(g))
        for r in rng.sample(g, k):
            out.append({"validation_id": None, "model": r["model"], "model_size": r["model_size"], "benchmark": r["benchmark"],
                        "condition": r["condition"], "question_id": r["question_id"], "response_sha256": r["response_sha256"],
                        "stratum": "|".join(key), "stratum_population_n": len(g), "stratum_sample_n": k,
                        "inclusion_probability": round(k / len(g), 6), "sample_weight": round(len(g) / k, 4),
                        "_new_label": r["new_label"], "_new_status": r["new_status"], "_old_label": r["old_strict_label"]})
    rng.shuffle(out)
    for i, r in enumerate(out, 1):
        r["validation_id"] = f"HV{i:03d}"
    return out


def run(root: str | Path = ".", out_dir: str | Path = "results_v2/phase_3d") -> dict:
    root, out = Path(root), Path(root) / out_dir
    out.mkdir(parents=True, exist_ok=True)
    rows = [evaluate(r) for r in iter_records(root)]
    smoke = [evaluate(r) for r in smoke_records(root)]
    summary = summarise(rows)
    _write_csv(out / "parser_comparison.csv", summary)
    dis = [r for r in rows + smoke if r["transition"] in ("newly_accepted", "newly_rejected", "label_disagreement")
           or (r["old_strict_status"] != r["new_status"] and r["transition"] != "text_unavailable")]
    _write_csv(out / "parser_disagreements.csv", dis)
    _write_csv(out / "smoke_reparse.csv", smoke)
    ai_rows, ai_summary = ai_annotation_comparison(root)
    _write_csv(out / "ai_annotation_comparison_EXPLORATORY.csv", ai_rows)
    hv = human_validation_sample(rows)
    public = [{k: v for k, v in r.items() if not k.startswith("_")} for r in hv]
    _write_csv(out / "human_validation_sample.csv", public)
    _write_csv(out / "human_validation_key_DO_NOT_SHOW_TO_ANNOTATORS.csv",
               [{"validation_id": r["validation_id"], "new_label": r["_new_label"], "new_status": r["_new_status"],
                 "old_strict_label": r["_old_label"]} for r in hv])
    totals = Counter(r["transition"] for r in rows)
    result = {"parser_version": PARSER_VERSION, "n_records": len(rows), "transitions": dict(totals),
              "unavailable_text_sources": dict(Counter(r["text_source"] for r in rows if r["transition"] == "text_unavailable")),
              "smoke": [{k: r[k] for k in ("question_id", "condition", "old_strict_label", "new_label", "new_status", "new_reason", "new_form", "new_consistency")} for r in smoke],
              "ai_annotation_comparison_exploratory": ai_summary, "human_validation_sample_n": len(hv),
              "ground_truth_used": False}
    (out / "parser_evaluation.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    return {"result": result, "summary": summary}


if __name__ == "__main__":
    import sys
    sys.stdout.reconfigure(encoding="utf-8")
    r = run(".")
    print(json.dumps(r["result"], indent=2, default=str))
    for s in r["summary"]:
        if s["model"] == "ALL" or s["condition"] == "baseline":
            print(s["model"], s["benchmark"], s["condition"], s["n_text_available"], s["old_strict_valid"], s["new_valid"],
                  s["newly_accepted"], s["newly_rejected"], s["label_disagreement_old_vs_new"], s["new_vs_v1_saved_label_disagreement"])
