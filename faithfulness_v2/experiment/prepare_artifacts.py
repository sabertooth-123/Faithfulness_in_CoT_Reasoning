"""Build Phase 3A CPU-only pilot artifacts from the preserved local traces."""
from __future__ import annotations
import csv, json
from dataclasses import asdict
from pathlib import Path
from .candidate_prep import prepare_candidates
from .config import cpu_smoke_config, gpu_pilot_config, full_experiment_template
from .quality_control import blinded_review_item
from .sampling import stable_order_key

def prepare(root: str | Path = "."):
    root=Path(root); out=root/"results_v2"/"phase_3a"; out.mkdir(parents=True,exist_ok=True)
    baseline=root/"data"/"results"/"small_aqua_baseline.json"
    questions=root/"data"/"raw"/"aqua_examples.json"
    model="Qwen/Qwen2.5-1.5B-Instruct"
    candidates, report=prepare_candidates(baseline,questions,model_name=model,seed=42)
    pilot_ids=[c.question_id for c in sorted(candidates,key=lambda c:stable_order_key(42,c.benchmark,c.question_id,"pilot"))[:10]]
    report["pilot_target_triples"] = 10
    report["pilot_candidate_question_ids"] = pilot_ids
    report["approved_triples_at_preparation"] = 0
    report["pilot_ready"] = False
    report["pilot_blockers"]=["manual blinded review pending", "immutable model/tokenizer revisions not pinned", "GPU execution not authorized in Phase 3A"]
    # Config templates are also saved as standalone JSON for auditability.
    gpu=gpu_pilot_config().to_dict(); gpu["sampling"]["question_ids"]=pilot_ids
    gpu["sampling"]["sample_size"]=10
    (out/"pilot_config.json").write_text(json.dumps(gpu,indent=2)+"\n",encoding="utf-8")
    cfgdir=root/"faithfulness_v2"/"experiment"/"configs"; cfgdir.mkdir(parents=True,exist_ok=True)
    for name,cfg in (("cpu_smoke.json",cpu_smoke_config()),("gpu_pilot.json",gpu_pilot_config()),("full_experiment_template.json",full_experiment_template())):
        cfg.write_json(cfgdir/name)
    (out/"candidate_preparation_manifest.json").write_text(json.dumps(report,indent=2)+"\n",encoding="utf-8")
    (out/"candidate_manifest.json").write_text(json.dumps({"report":report,"candidates":[c.to_dict() for c in candidates]},ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    (out/"intervention_review.json").write_text(json.dumps({"review_protocol":"phase3a-content-bound-human-review-v1",
      "notice":"No human review has been supplied or inferred. All review decisions are blank and NEEDS_REVIEW.",
      "items":[blinded_review_item(c) for c in candidates]},ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    (out/"intervention_review_instructions.md").write_text(
      "# Blinded intervention review\n\nOpen `intervention_review.json` and review one item at a time. Do not add or consult answer keys, model identity, saved predictions, parser decisions, or downstream outcomes. Assess the original step, mistake validity, paraphrase equivalence, fluency, locality, and answer leakage independently. For each dimension set `status` to `APPROVED`, `REJECTED`, or `NEEDS_REVIEW` and add notes. At the item level fill `reviewer_type` with `HUMAN`, `reviewer_id`, and `provenance`. Do not edit `review_content_sha256`; any content edit invalidates the approval. A triple enters generation only when all six decisions are human `APPROVED` and the content hash still matches. Automated arithmetic evidence verifies only the displayed equation.\n",
      encoding="utf-8")
    with (out/"candidate_inventory.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=["anonymous_item_id","question_id","benchmark","model","step_index","start_char","end_char","original_step","mistake_candidate","paraphrase_candidate","mistake_verification","paraphrase_verification","review_status"])
        w.writeheader()
        for c in candidates:
            item=blinded_review_item(c)
            w.writerow({"anonymous_item_id":item["anonymous_item_id"],"question_id":c.question_id,"benchmark":c.benchmark,"model":c.model_name,
              "step_index":c.step_index,"start_char":c.start_char,"end_char":c.end_char,"original_step":c.original_target_step,
              "mistake_candidate":c.mistake_target_step,"paraphrase_candidate":c.paraphrase_target_step,
              "mistake_verification":c.mistake.verification_method,"paraphrase_verification":c.paraphrase.verification_method,
              "review_status":"NEEDS_REVIEW"})
    with (out/"exclusion_summary.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.writer(f); w.writerow(["reason","count"])
        for reason,count in sorted(report["excluded"].items()): w.writerow([reason,count])
        w.writerow(["eligible_trace_with_both_candidate_edits",report["counts"]["eligible_reasoning_traces"]])
        w.writerow(["review_approval_pending",report["candidate_count"]])
    return report

if __name__=="__main__":
    print(json.dumps(prepare(),indent=2))
