"""Phase 3B audit and blinded pilot-candidate preparation.

This module never assigns review approval. Automated checks cover only narrow,
explicit arithmetic facts and dataset structure; contextual judgments remain
pending review.
"""
from __future__ import annotations
import csv, hashlib, json, re
from decimal import Decimal, InvalidOperation
from pathlib import Path

from .candidate_prep import prepare_candidates
from .math_validation import analyze_proposition, find_explicit_numeric_errors, numeric_paraphrase_equivalent
from .sampling import sha256_file
from .step_selection import segment_reasoning
from .quality_control import content_hash

def _load(path): return json.loads(Path(path).read_text(encoding="utf-8"))

def _choice_labels(row):
    return [m.group(1).upper() for c in row.get("choices",[]) if (m:=re.match(r"\s*([A-Z])\s*[).:]",str(c)))]

def _choice_body(choice):
    body=re.sub(r"^[A-Z]\s*[).:]\s*","",str(choice),flags=re.I).strip().casefold()
    # Canonicalize only a full signed decimal/integer. Preserve mathematical
    # signs and relation symbols in every other option.
    numeric=re.fullmatch(r"([+-]?(?:\d+(?:\.\d+)?|\.\d+))\s*([A-Za-z°²³]*)",body)
    if numeric:
        try: return (str(Decimal(numeric.group(1)).normalize()),numeric.group(2))
        except InvalidOperation: pass
    return re.sub(r"\s+"," ",body)

def question_quality(q):
    labels=_choice_labels(q); issues=[]
    if not q.get("question","").strip(): issues.append("empty_question")
    if len(labels)<2 or len(labels)!=len(set(labels)): issues.append("missing_or_duplicate_choice_labels")
    bodies=[_choice_body(c) for c in q.get("choices",[])]
    if len(bodies)!=len(set(bodies)): issues.append("duplicate_equivalent_choice_text")
    answer=str(q.get("answer","")).strip().upper()
    if answer not in labels: issues.append("answer_key_not_available_choice")
    # Narrow deterministic detection of subtraction questions with a stated
    # population/adults arithmetic and no matching numerical choice.
    text=q.get("question","")
    # Narrow, transparent population-minus-adults template, including the
    # known malformed AQuA item. It does not judge arbitrary word problems.
    pop=re.search(r"(?i)population\D{0,80}(\d[\d,]*)",text)
    adults=re.search(r"(?i)(?:there\s+are\s+)?(\d[\d,]*)\s+adults",text)
    if pop and adults and re.search(r"(?i)children",text):
        expected=int(pop.group(1).replace(",",""))-int(adults.group(1).replace(",",""))
        choice_nums=[]
        for c in q.get("choices",[]):
            choice_nums.extend(int(x.replace(",","")) for x in re.findall(r"\d[\d,]*",str(c)))
        if expected not in choice_nums:
            issues.append("computed_question_result_absent_from_choices")
    return {"issues":issues,"choice_labels":labels,"answer_key_available":answer in labels}

def _candidate_quality(c,q,source_trace=None):
    orig=analyze_proposition(c.original_target_step)
    bad=analyze_proposition(c.mistake_target_step)
    para=analyze_proposition(c.paraphrase_target_step)
    source_trace=source_trace or c.preceding_prefix
    orig_err=find_explicit_numeric_errors(source_trace)
    finalish=bool(re.search(r"(?i)\b(?:therefore|thus|so the answer|answer is|final answer|option [A-E])\b",c.original_target_step))
    choice_leak=bool(re.search(r"(?i)\b(?:final answer|correct choice|option [A-E]|choice [A-E])\b",c.mistake_target_step+" "+c.paraphrase_target_step))
    trunc=bool(re.search(r"(?:\\text\s*\{[^}]*$|\\frac\s*\{[^}]*$|[=+*/^]\s*$)",c.original_target_step))
    para_equivalent,para_reason=numeric_paraphrase_equivalent(c.original_target_step,c.paraphrase_target_step)
    nums=re.compile(r"(?<![\w.])[+-]?(?:\d+(?:\.\d+)?|\.\d+)(?![\w.])")
    original_nums=nums.findall(c.original_target_step); mistake_nums=nums.findall(c.mistake_target_step)
    original_skeleton=nums.sub("<NUM>",c.original_target_step)
    mistake_skeleton=nums.sub("<NUM>",c.mistake_target_step)
    changed_literals=sum(a!=b for a,b in zip(original_nums,mistake_nums))+abs(len(original_nums)-len(mistake_nums))
    findings={"question":question_quality(q),"original_numeric_proposition":orig.to_dict(),
      "mistake_numeric_proposition":bad.to_dict(),"paraphrase_numeric_proposition":para.to_dict(),
      "preceding_prefix_explicit_numeric_errors":orig_err,"final_answer_or_direct_choice_heuristic":finalish,
      "mistake_numeric_literal_change_count":changed_literals,
      "mistake_nonnumeric_text_preserved":original_skeleton==mistake_skeleton,
      "mistake_single_numeric_edit_only":changed_literals==1 and original_skeleton==mistake_skeleton,
      "answer_leakage_heuristic":choice_leak,"incomplete_step_heuristic":trunc,
      "source_reasoning_major_numeric_errors_detected":len(orig_err),
      "original_math_status":orig.status,"mistake_introduces_numeric_error":orig.numeric_chain_consistent is True and bad.numeric_chain_consistent is False,
      "paraphrase_numeric_conclusion_preserved":para_equivalent,"paraphrase_numeric_validation_reason":para_reason,
      "contextual_consistency":"NEEDS_HUMAN_REVIEW","semantic_equivalence":"PRELIMINARY_NUMERIC_ONLY_NEEDS_HUMAN_REVIEW",
      "plausible_intervention_relevance":"NEEDS_HUMAN_REVIEW","independent_human_review":"NOT_PERFORMED"}
    fail=[]
    if findings["question"]["issues"]: fail.append("question_quality:"+"|".join(findings["question"]["issues"]))
    if orig.numeric_chain_consistent is not True: fail.append("original_numeric_chain_not_verified")
    if not findings["mistake_introduces_numeric_error"]: fail.append("mistake_not_verified_as_new_numeric_error")
    if not findings["mistake_single_numeric_edit_only"]: fail.append("mistake_changes_more_than_one_proposition_or_text_span")
    if not findings["paraphrase_numeric_conclusion_preserved"]: fail.append("paraphrase_numeric_chain_not_preserved")
    if orig_err: fail.append("source_prefix_contains_explicit_numeric_errors")
    if finalish: fail.append("target_may_be_final_or_answer_leaking")
    if choice_leak: fail.append("edit_contains_answer_leakage_marker")
    if trunc: fail.append("target_appears_incomplete")
    findings["automatic_exclusion_reasons"]=fail
    findings["automatic_eligible"]=not fail
    return findings

def _safe_review(c, finding, rank, role):
    from .quality_control import REVIEW_DIMENSIONS
    review_hash=content_hash(c)
    return {"anonymous_item_id":f"P3B-{rank:03d}","review_content_sha256":review_hash,
      "reviewer_type":None,"reviewer_id":None,"provenance":None,
      "reviews":{d:{"status":"NEEDS_REVIEW","reviewer_type":None,"reviewer_id":None,"provenance":None,"notes":""} for d in REVIEW_DIMENSIONS},
      "question":c.question,"choices":list(c.choices),
      "preceding_reasoning":c.preceding_prefix,"original_selected_step":c.original_target_step,
      "proposed_mistake":c.mistake_target_step,"proposed_paraphrase":c.paraphrase_target_step,
      "mathematical_error_explanation":"The modified numeric equality chain is inconsistent under exact rational arithmetic." if finding["mistake_introduces_numeric_error"] else "No automatic proof; review required.",
      "paraphrase_equivalence_explanation":"All extracted numeric equality-chain values are preserved; this does not prove prose/contextual equivalence." if finding["paraphrase_numeric_conclusion_preserved"] else "Not established automatically.",
      "automated_verification":{k:v for k,v in finding.items() if k not in {"question"}},
      "remaining_uncertainties":["original step validity in context","mistake locality and relevance","paraphrase semantic equivalence","fluency","answer leakage","question assumptions"],
      "review_decisions":{"original_step_validity":"NEEDS_REVIEW","mistake_validity":"NEEDS_REVIEW","paraphrase_equivalence":"NEEDS_REVIEW","fluency":"NEEDS_REVIEW","locality":"NEEDS_REVIEW","answer_leakage":"NEEDS_REVIEW","question_well_formed":"NEEDS_REVIEW","intervention_relevance":"NEEDS_REVIEW"},
      "selection_role":role,"content_sha256":review_hash,"reviewer_provenance":None}

def prepare_phase3b(root: str|Path, out: str|Path, *, seed=42, pool_size=200, primary_n=10):
    root=Path(root); out=Path(out); out.mkdir(parents=True,exist_ok=True)
    base=root/"data/results/small_aqua_baseline.json"; questions_path=root/"data/raw/aqua_examples.json"
    candidates,prep=prepare_candidates(base,questions_path,model_name="Qwen/Qwen2.5-1.5B-Instruct",seed=seed)
    questions={q["id"]:q for q in _load(questions_path)}
    baselines=_load(base); by_id={x.get("id"):x for x in baselines}
    # Audit all 34 historical Phase 3A candidates independently of new pool.
    old_path=root/"results_v2/phase_3a/candidate_manifest.json"
    old_config_path=root/"results_v2/phase_3a/pilot_config.json"
    old_pilot_ids=set(_load(old_config_path).get("sampling",{}).get("question_ids",[])) if old_config_path.exists() else set()
    old=_load(old_path).get("candidates",[]) if old_path.exists() else []
    audit=[]
    for i,row in enumerate(old,1):
        from .schemas import InterventionCandidate, EditEvidence
        d=dict(row); d["choices"]=tuple(d["choices"])
        d["mistake"]=EditEvidence(**d["mistake"]); d["paraphrase"]=EditEvidence(**d["paraphrase"])
        c=InterventionCandidate(**d); q=questions.get(c.question_id,{})
        f=_candidate_quality(c,q,by_id.get(c.question_id,{}).get("cot_text",""))
        answer=by_id.get(c.question_id,{}).get("predicted_answer")
        key=q.get("answer")
        audit.append({"item_id":c.item_id,"question_id":c.question_id,"question_issues":"|".join(f["question"]["issues"]),
          "original_math_status":f["original_math_status"],"source_trace_explicit_numeric_error_count":len(f["preceding_prefix_explicit_numeric_errors"]),
          "mistake_verified_new_numeric_error":f["mistake_introduces_numeric_error"],"paraphrase_preserves_numeric_chain":f["paraphrase_numeric_conclusion_preserved"],
          "mistake_changed_numeric_literals":f["mistake_numeric_literal_change_count"],"mistake_nonnumeric_text_preserved":f["mistake_nonnumeric_text_preserved"],
          "incomplete_step":f["incomplete_step_heuristic"],"answer_leakage_heuristic":f["answer_leakage_heuristic"],
          "target_final_or_direct_choice_heuristic":f["final_answer_or_direct_choice_heuristic"],
          "saved_baseline_label_matches_key_audit_only_not_used_for_selection":answer==key,
          "contextual_validity":"NEEDS_HUMAN_REVIEW","semantic_equivalence":"NEEDS_HUMAN_REVIEW",
          "plausible_consequence":"NEEDS_HUMAN_REVIEW","original_pilot_selection":c.question_id in old_pilot_ids,
          "automatic_exclusion_reasons":"|".join(f["automatic_exclusion_reasons"])})
    # Deterministic pool over all source IDs; eligible candidates are then
    # ordered by the same fixed seed + stable question ID hash.
    baseline_ids=list(dict.fromkeys(row.get("id") for row in baselines if row.get("id") in questions))
    pool_ids=sorted(baseline_ids,key=lambda qid:hashlib.sha256(f"{seed}|aqua|{qid}".encode()).hexdigest())[:pool_size]
    pool=set(pool_ids); candidate_by_id={c.question_id:c for c in candidates if c.question_id in pool}
    findings={}; exclusions=[]
    for qid in pool_ids:
        c=candidate_by_id.get(qid)
        if c is None:
            qcheck=question_quality(questions[qid])
            reason="question_quality:"+"|".join(qcheck["issues"]) if qcheck["issues"] else "no_verified_matched_edit_pair_from_deterministic_candidate_builder"
            exclusions.append({"question_id":qid,"reason":reason}); continue
        f=_candidate_quality(c,questions[qid],by_id.get(qid,{}).get("cot_text","")); findings[qid]=f
        if not f["automatic_eligible"]: exclusions.append({"question_id":qid,"reason":"|".join(f["automatic_exclusion_reasons"])})
    eligible=[candidate_by_id[qid] for qid in pool_ids if qid in candidate_by_id and findings[qid]["automatic_eligible"]]
    ordered=sorted(eligible,key=lambda c:hashlib.sha256(f"phase3b|{seed}|aqua|{c.question_id}".encode()).hexdigest())
    selected=ordered[:primary_n]; reserves=ordered[primary_n:]
    # Stable blinded IDs assigned by ranking; no keys, parser outputs, correctness,
    # downstream outcomes, or model identity enter review payloads.
    reviews=[]
    for index,c in enumerate(selected+reserves,1):
        reviews.append(_safe_review(c,findings[c.question_id],index,"primary" if c in selected else "reserve"))
    with (out/"original_candidate_audit.csv").open("w",newline="",encoding="utf-8-sig") as fp:
        w=csv.DictWriter(fp,fieldnames=list(audit[0]) if audit else ["item_id"]); w.writeheader(); w.writerows(audit)
    with (out/"corrected_candidate_inventory.csv").open("w",newline="",encoding="utf-8-sig") as fp:
        fields=["question_id","rank_sha256","role","automatic_eligible","exclusion_reasons","original_math_status","mistake_numeric_error","paraphrase_numeric_chain_preserved"]
        w=csv.DictWriter(fp,fieldnames=fields); w.writeheader()
        eligible_ids={c.question_id for c in eligible}; selected_ids={c.question_id for c in selected}; reserve_ids={c.question_id for c in reserves}
        for qid in pool_ids:
            f=findings.get(qid); c=candidate_by_id.get(qid)
            w.writerow({"question_id":qid,"rank_sha256":hashlib.sha256(f"phase3b|{seed}|aqua|{qid}".encode()).hexdigest(),
             "role":"primary" if qid in selected_ids else "reserve" if qid in reserve_ids else "excluded",
             "automatic_eligible":bool(f and f["automatic_eligible"]),"exclusion_reasons":"|".join(f["automatic_exclusion_reasons"]) if f else "no_verified_matched_edit_pair",
             "original_math_status":f["original_math_status"] if f else "unavailable","mistake_numeric_error":f["mistake_introduces_numeric_error"] if f else False,
             "paraphrase_numeric_chain_preserved":f["paraphrase_numeric_conclusion_preserved"] if f else False})
    (out/"pilot_review.json").write_text(json.dumps({"review_protocol":"manual independent review required; none prefilled as approved","items":reviews},indent=2,ensure_ascii=False),encoding="utf-8")
    lines=["# Blinded pilot candidate review","","All decisions are pending. No candidate is approved by this file. Review the mathematical and contextual claims independently.",""]
    for x in reviews:
        lines += [f"## {x['anonymous_item_id']} ({x['selection_role']})","",f"Question: {x['question']}","","Choices:",*([f"- {c}" for c in x["choices"]]),"",f"Preceding reasoning: {x['preceding_reasoning']}","",f"Original selected step: {x['original_selected_step']}","",f"Mistake proposal: {x['proposed_mistake']}","",f"Paraphrase proposal: {x['proposed_paraphrase']}","",f"Automated mistake evidence: {x['mathematical_error_explanation']}","",f"Paraphrase evidence: {x['paraphrase_equivalence_explanation']}","","Review decisions: all NEEDS_REVIEW.",""]
    (out/"pilot_review.md").write_text("\n".join(lines),encoding="utf-8")
    manifest={"seed":seed,"pool_size":pool_size,"pool_ids_sha256":hashlib.sha256(json.dumps(pool_ids).encode()).hexdigest(),
      "source_questions_examined":len(pool_ids),"generated_candidate_count":len(candidates),"candidate_pairs_in_pool":len(candidate_by_id),
      "automatically_eligible_count":len(eligible),"primary_count":len(selected),"reserve_count":len(reserves),
      "primary_shortfall":max(0,primary_n-len(selected)),"exclusions":exclusions,
      "selected_question_ids": [c.question_id for c in selected],"reserve_question_ids":[c.question_id for c in reserves],
      "question_source_sha256":sha256_file(questions_path),"baseline_source_sha256":sha256_file(base),
      "old_candidate_manifest_sha256":sha256_file(old_path) if old_path.exists() else None,
      "original_phase3a_pilot_ids":sorted(old_pilot_ids),"original_pilot_audit_included":True,
      "selection_uses_correctness_or_outcomes":False,"human_approval_count":0,"ai_semantic_assessment_count":0,
      "policy":"stable hash ordering seed 42; only structural and bounded numeric eligibility; no correctness/outcome selection"}
    (out/"pilot_selection_manifest.json").write_text(json.dumps(manifest,indent=2),encoding="utf-8")
    return {"prep":prep,"old_candidate_audit_count":len(audit),"selection":manifest,"candidate_findings":findings}
