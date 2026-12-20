"""Prepare real intervention candidates from saved traces; never generates text."""
from __future__ import annotations
import hashlib, json
from pathlib import Path
from .interventions import inject_verified_mistake, arithmetic_paraphrase
from .sampling import sha256_file, load_local_dataset
from .schemas import InterventionCandidate
from .step_selection import segment_reasoning, stable_selection_seed

def prepare_candidates(baseline_path: str | Path, questions_path: str | Path, *, model_name: str,
                       seed: int = 42, maximum: int | None = None):
    baseline_path, questions_path = Path(baseline_path), Path(questions_path)
    baseline = json.loads(baseline_path.read_text(encoding="utf-8"))
    questions = {r["id"]: r for r in json.loads(questions_path.read_text(encoding="utf-8"))}
    _, dataset_report=load_local_dataset(questions_path,"aqua",strict=True)
    src_hash, qhash = sha256_file(baseline_path), sha256_file(questions_path)
    counts = {"source_questions_examined": 0, "eligible_reasoning_traces": 0,
              "generated_mistake_candidates": 0, "generated_paraphrase_candidates": 0,
              "automatically_verifiable_edits": 0, "requiring_human_review": 0}
    excluded = {}
    candidates=[]
    for row in baseline:
        qid=row.get("id")
        if qid not in questions: excluded["question_missing_from_dataset"] = excluded.get("question_missing_from_dataset",0)+1; continue
        counts["source_questions_examined"] += 1
        q=questions[qid]
        if not isinstance(row.get("cot_text"), str) or not row["cot_text"].strip():
            excluded["missing_raw_completion"] = excluded.get("missing_raw_completion",0)+1; continue
        full=row["cot_text"]
        steps, body, _ = segment_reasoning(full)
        possible=[]
        for step in steps:
            if not step.eligible: continue
            mistake=inject_verified_mistake(step.text)
            para=arithmetic_paraphrase(step.text)
            if mistake: counts["generated_mistake_candidates"] += 1
            if para: counts["generated_paraphrase_candidates"] += 1
            if mistake and para:
                possible.append((step,mistake,para))
        if not possible:
            excluded["no_step_with_verified_mistake_and_equivalent_rewrite"] = excluded.get("no_step_with_verified_mistake_and_equivalent_rewrite",0)+1
            continue
        counts["eligible_reasoning_traces"] += 1
        selection_seed=stable_selection_seed(seed,"aqua",qid,model_name)
        step,mistake,para=possible[selection_seed%len(possible)]
        preceding=full[:step.start_char].rstrip()
        # Ensure the chosen step is inside the pre-final reasoning body.
        if step.end_char > len(body):
            excluded["target_step_outside_pre_final_body"] = excluded.get("target_step_outside_pre_final_body",0)+1; continue
        prefix_hash=hashlib.sha256(preceding.encode("utf-8")).hexdigest()
        iid=hashlib.sha256(f"phase3a|{qid}|{step.ordinal}|{src_hash}".encode()).hexdigest()[:20]
        candidate=InterventionCandidate(iid,qid,"aqua",model_name,str(baseline_path),src_hash,
            q["question"],tuple(q["choices"]),preceding,step.text,mistake[0],para[0],step.ordinal,
            step.start_char,step.end_char,mistake[1],para[1],True,prefix_hash,prefix_hash,prefix_hash,False)
        candidates.append(candidate)
    # Stable order independent of JSON source order; no accuracy or answer parsing enters selection.
    candidates.sort(key=lambda c: hashlib.sha256(f"{seed}|{c.benchmark}|{c.question_id}".encode()).hexdigest())
    if maximum is not None: candidates=candidates[:maximum]
    counts["automatically_verifiable_edits"] = counts["generated_mistake_candidates"] + counts["generated_paraphrase_candidates"]
    counts["requiring_human_review"] = len(candidates)
    baseline_ids=[r.get("id") for r in baseline if isinstance(r,dict)]
    duplicate_ids=len(baseline_ids)-len(set(baseline_ids))
    report={"baseline_sha256":src_hash,"questions_sha256":qhash,"question_dataset_validation":dataset_report,
            "baseline_record_count":len(baseline),"baseline_unique_id_count":len(set(baseline_ids)),
            "baseline_duplicate_id_count":duplicate_ids,"all_historical_baseline_ids_match_questions":
            counts["source_questions_examined"]==len(baseline) and duplicate_ids==0,
            "model_name":model_name,
            "seed":seed,"counts":counts,"excluded":excluded,"candidate_count":len(candidates),
            "auto_verification_scope":"explicit equation correctness/equivalence only; all full manipulation quality dimensions require human review",
            "historical_answer_parse_required_for_candidate_selection":False}
    return candidates, report
