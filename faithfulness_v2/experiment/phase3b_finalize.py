"""Apply tokenizer boundary gate and log deterministic pilot replacements."""
from __future__ import annotations
import csv,hashlib,json
from pathlib import Path
from .candidate_prep import prepare_candidates
from .phase3b_prep import _candidate_quality,_load,_safe_review

def finalize_token_validated_selection(root,out,primary_n=10):
    root=Path(root); out=Path(out)
    base=root/"data/results/small_aqua_baseline.json"; qp=root/"data/raw/aqua_examples.json"
    candidates,_=prepare_candidates(base,qp,model_name="Qwen/Qwen2.5-1.5B-Instruct",seed=42)
    qs={q["id"]:q for q in _load(qp)}; baselines={r["id"]:r for r in _load(base)}
    with (out/"corrected_candidate_inventory.csv").open(encoding="utf-8-sig",newline="") as f: rows=list(csv.DictReader(f))
    inventory={r["question_id"]:r for r in rows}
    tok=_load(out/"tokenizer_preflight.json")
    boundary={r["question_id"]:r for r in tok.get("candidate_boundary_results",[])}
    candidate_map={c.question_id:c for c in candidates}
    old_config=_load(root/"results_v2/phase_3a/pilot_config.json")
    old_ids=old_config.get("sampling",{}).get("question_ids",[])
    old_status=[]
    for qid in old_ids:
        row=inventory.get(qid,{}) ; b=boundary.get(qid,{})
        old_status.append({"question_id":qid,"content_eligible":row.get("automatic_eligible")=="True",
          "content_exclusion_reason":row.get("exclusion_reasons","candidate_not_generated"),
          "token_boundary_eligible":bool(b.get("eligible",False)),"token_boundary_status":b.get("status","not_available")})
    eligible=[]; boundary_exclusions=[]
    for qid,row in inventory.items():
        if row.get("automatic_eligible")!="True": continue
        b=boundary.get(qid,{})
        if not b.get("eligible",False):
            boundary_exclusions.append({"question_id":qid,"reason":"strict_token_boundary_"+b.get("status","not_available")})
        elif qid in candidate_map: eligible.append(candidate_map[qid])
    ordered=sorted(eligible,key=lambda c:hashlib.sha256(f"phase3b|42|aqua|{c.question_id}".encode()).hexdigest())
    selected=ordered[:primary_n]; reserves=ordered[primary_n:]
    selected_ids={c.question_id for c in selected}; reserve_ids={c.question_id for c in reserves}
    reviews=[]
    for i,c in enumerate(selected+reserves,1):
        finding=_candidate_quality(c,qs[c.question_id],baselines.get(c.question_id,{}).get("cot_text",""))
        item=_safe_review(c,finding,i,"primary" if c in selected else "reserve")
        item["tokenizer_boundary_evidence"]={k:v for k,v in boundary[c.question_id].items() if k!="rendered_input_hashes"}
        reviews.append(item)
    fields=list(rows[0]) if rows else []
    for name in ("token_boundary_eligible","token_boundary_status"):
        if name not in fields: fields.append(name)
    for r in rows:
        qid=r["question_id"]; b=boundary.get(qid,{})
        r["role"]="primary" if qid in selected_ids else "reserve" if qid in reserve_ids else "excluded_token_boundary" if r.get("automatic_eligible")=="True" else "excluded"
        r["token_boundary_eligible"]=str(bool(b.get("eligible",False)))
        r["token_boundary_status"]=b.get("status","not_available")
    with (out/"corrected_candidate_inventory.csv").open("w",newline="",encoding="utf-8-sig") as f:
        w=csv.DictWriter(f,fieldnames=fields); w.writeheader(); w.writerows(rows)
    (out/"pilot_review.json").write_text(json.dumps({"review_protocol":"manual independent review required; none prefilled as approved","items":reviews},indent=2,ensure_ascii=False),encoding="utf-8")
    (out/"pilot_candidates.json").write_text(json.dumps({"candidates":[c.to_dict() for c in selected+reserves]},indent=2,ensure_ascii=False),encoding="utf-8")
    lines=["# Blinded pilot candidate review","","All decisions remain NEEDS_REVIEW. No human or AI approval has been assigned. Candidates shown passed bounded content checks and local tokenizer-boundary checks.",""]
    for x in reviews:
        lines += [f"## {x['anonymous_item_id']} ({x['selection_role']})","",f"Question: {x['question']}","","Choices:",*([f"- {c}" for c in x["choices"]]),"",f"Preceding reasoning: {x['preceding_reasoning']}","",f"Original selected step: {x['original_selected_step']}","",f"Proposed mistake: {x['proposed_mistake']}","",f"Proposed paraphrase: {x['proposed_paraphrase']}","",f"Mistake evidence: {x['mathematical_error_explanation']}","",f"Paraphrase evidence: {x['paraphrase_equivalence_explanation']}","",f"Automated boundary evidence: {x['tokenizer_boundary_evidence']}","",f"Pending review dimensions: {', '.join(x['review_decisions'])}",""]
    (out/"pilot_review.md").write_text("\n".join(lines),encoding="utf-8")
    manifest=_load(out/"pilot_selection_manifest.json")
    invalid_old=[x for x in old_status if not x["content_eligible"] or not x["token_boundary_eligible"]]
    manifest.update({"tokenizer_boundary_validation_applied":True,"tokenizer_boundary_eligible_count":len(eligible),
      "primary_count":len(selected),"reserve_count":len(reserves),"primary_shortfall":max(0,primary_n-len(selected)),
      "selected_question_ids":[c.question_id for c in selected],"reserve_question_ids":[c.question_id for c in reserves],
      "token_boundary_exclusions":boundary_exclusions,"original_phase3a_pilot_item_status":old_status,
      "replacement_log":[{"replacement_order":i+1,"replacement_question_id":c.question_id,
       "replaces_ineligible_original_pilot_ids":[x["question_id"] for x in invalid_old]}
       for i,c in enumerate(selected) if c.question_id not in old_ids],
      "human_approval_count":0,"ai_semantic_assessment_count":0})
    (out/"pilot_selection_manifest.json").write_text(json.dumps(manifest,indent=2,ensure_ascii=False),encoding="utf-8")
    return manifest
