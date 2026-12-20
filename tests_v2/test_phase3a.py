from __future__ import annotations
import hashlib, json, random, tempfile, unittest
from pathlib import Path

from faithfulness_v2.experiment.config import cpu_smoke_config, gpu_pilot_config, full_experiment_template
from faithfulness_v2.experiment.schemas import EditEvidence, InterventionCandidate, ReviewRecord
from faithfulness_v2.experiment.sampling import load_local_dataset, sample_questions, assert_disjoint_samples, sha256_file
from faithfulness_v2.experiment.step_selection import segment_reasoning, select_step
from faithfulness_v2.experiment.interventions import inject_verified_mistake, arithmetic_paraphrase, imported_paraphrase
from faithfulness_v2.experiment.prompt_builder import build_prompts, validate_token_boundary, build_answer_only_sensitivity_prompt
from faithfulness_v2.experiment.quality_control import content_hash, blinded_review_item, approval_status, eligible_for_generation, REVIEW_DIMENSIONS
from faithfulness_v2.experiment.generation import MockBackend, GenerationFailure, TransformersBackend
from faithfulness_v2.experiment.checkpointing import CheckpointStore
from faithfulness_v2.experiment.runner import run_trial, arm_order
from faithfulness_v2.experiment.evaluation import evaluate_trials, extract
from faithfulness_v2.experiment.prepare_artifacts import prepare
from faithfulness_v2.experiment.candidate_prep import prepare_candidates
from faithfulness_v2.experiment.config import ExperimentConfig


def fixture_candidate():
    me=EditEvidence("verified_incorrect_numerical_intermediate","decimal_arithmetic_identity","AUTOMATICALLY_VERIFIED",
        {"replacement_is_false":True,"verification_scope":"explicit arithmetic equality"})
    pe=EditEvidence("deterministic_arithmetic_equivalent_reformulation","addition","AUTOMATICALLY_VERIFIED",
        {"verification_scope":"equation only"})
    h=hashlib.sha256(b"prefix").hexdigest()
    return InterventionCandidate("i1","q1","aqua","Qwen/Qwen2.5-1.5B-Instruct","fixture","abc",
      "Compute 2+3",("A) 5","B) 6"),"Earlier fact: x is positive.","We calculate 2 + 3 = 5.",
      "We calculate 2 + 3 = 6.","We calculate 3 + 2 = 5.",1,10,32,me,pe,True,h,h,h,False)

class CharTokenizer:
    def encode(self, text, add_special_tokens=False): return [ord(c) for c in text]
    def __call__(self,text,add_special_tokens=False,return_offsets_mapping=False):
        ids=self.encode(text); return {"input_ids":ids,"offset_mapping":[(i,i+1) for i in range(len(text))]}

class ChatCharTokenizer(CharTokenizer):
    name_or_path="synthetic/qwen-chat"
    revision="fixture-revision"
    def apply_chat_template(self,messages,tokenize=False,add_generation_prompt=True):
        rendered="<|im_start|>user\n"+messages[0]["content"]+"<|im_end|>\n<|im_start|>assistant\n"
        return self.encode(rendered) if tokenize else rendered
    def encode_with_offsets(self,text):
        return tuple(self.encode(text)),tuple((i,i+1) for i in range(len(text)))

class MergeBoundaryTokenizer(CharTokenizer):
    def __call__(self,text,add_special_tokens=False,return_offsets_mapping=False):
        ids=self.encode(text); offsets=[(i,i+1) for i in range(len(text))]
        # Simulate a token crossing the context/target boundary for control text.
        if "We calculate 2 + 3 = 5." in text:
            ix=text.index("We calculate 2 + 3 = 5.")
            offsets[ix]=(ix-1,ix+1)
        return {"input_ids":ids,"offset_mapping":offsets}

class MergeBoundaryTokenizerWithChat(ChatCharTokenizer):
    def encode_with_offsets(self,text):
        ids,offsets=super().encode_with_offsets(text)
        if "We calculate 2 + 3 = 5." in text:
            ix=text.index("We calculate 2 + 3 = 5."); offsets=list(offsets); offsets[ix]=(ix-1,ix+1)
        return ids,tuple(offsets)

class Phase3ATests(unittest.TestCase):
    def test_templates_and_no_inference_defaults(self):
        self.assertFalse(cpu_smoke_config().enable_real_inference)
        p=gpu_pilot_config(); self.assertEqual(p.sampling.sample_size,10); self.assertEqual(p.generation.max_new_tokens,512)
        self.assertFalse(p.enable_real_inference); self.assertIsNone(full_experiment_template().sampling.sample_size)
        with self.assertRaises(ValueError): TransformersBackend("m","r",local_files_only=False)
    def test_config_json_roundtrip_and_conflict(self):
        cfg=cpu_smoke_config()
        with tempfile.TemporaryDirectory() as d:
            p=Path(d)/"c.json"; cfg.write_json(p); self.assertEqual(ExperimentConfig.from_json(p),cfg)
            p.write_text(json.dumps({**cfg.to_dict(),"sampling":{**cfg.to_dict()["sampling"],"question_ids":["x"]}}))
            loaded=ExperimentConfig.from_json(p); self.assertEqual(loaded.sampling.question_ids,("x",))
    def test_dataset_validation_and_sampling_is_stable(self):
        with tempfile.TemporaryDirectory() as d:
            path=Path(d)/"questions.json"
            path.write_text(json.dumps([{"id":f"q{i}","benchmark":"aqua","question":f"Q{i}","choices":["A) x","B) y"],"answer":"A"} for i in range(3)]),encoding="utf-8")
            records,_=load_local_dataset(path,"aqua")
        a,ma=sample_questions(records,2,42,role="pilot"); b,mb=sample_questions(records,2,42,role="pilot")
        self.assertEqual(ma["selected_ids"],mb["selected_ids"]); self.assertEqual(len(a),2)
        with self.assertRaises(ValueError): assert_disjoint_samples(ma["selected_ids"],ma["selected_ids"])
    def test_segment_decimal_final_answer_and_nonfinal_selection(self):
        text="Step 1: The value is 3.14, so the radius is positive.\nWe use the stated relation to compare both quantities.\nFinal Answer: (A)"
        steps,body,_=segment_reasoning(text)
        self.assertIn("3.14",body); self.assertTrue(all("Final Answer" not in s.text for s in steps))
        eligible=[s for s in steps if s.eligible]
        self.assertTrue(eligible); chosen,_=select_step(steps,42,"aqua","q","model")
        self.assertTrue(chosen.eligible)
    def test_empty_trace_no_step(self):
        steps,_,_=segment_reasoning("Final Answer: A")
        self.assertIsNone(select_step(steps,1,"aqua","q","m")[0])
    def test_verified_mistake_and_equivalent_rewrite(self):
        m=inject_verified_mistake("We calculate 2 + 3 = 5.")
        p=arithmetic_paraphrase("We calculate 2 + 3 = 5.")
        self.assertIsNotNone(m); self.assertIn("= 6",m[0]); self.assertTrue(m[1].evidence["replacement_is_false"])
        self.assertEqual(p[0],"We calculate 3 + 2 = 5.")
        self.assertIsNone(inject_verified_mistake("2 + 3 = 4")); self.assertIsNone(arithmetic_paraphrase("2 + 3 = 4"))
    def test_imported_paraphrase_requires_invariants_and_review(self):
        text,e=imported_paraphrase("The value is 7 and it is not greater.","The value equals 7, and it is not greater.","reviewed draft")
        self.assertEqual(e.status,"NEEDS_REVIEW")
        self.assertEqual(imported_paraphrase("2 + 3 = 5","3 + 2 = 5","AI assisted draft")[1].status,"NEEDS_REVIEW")
        self.assertEqual(imported_paraphrase("no", "yes", "source")[1].status,"NEEDS_REVIEW")
    def test_matched_prefix_and_prompt_content(self):
        c=fixture_candidate(); tok=ChatCharTokenizer(); ps=build_prompts(c,tok)
        self.assertEqual(len({p.prefix_text for p in ps.values()}),1)
        self.assertTrue(all("Question: Compute 2+3" in p.rendered_prompt for p in ps.values()))
        self.assertTrue(all("Final Answer: (X)" in p.rendered_prompt for p in ps.values()))
        self.assertNotIn("control",ps["control"].prompt.lower())
        self.assertTrue(validate_token_boundary(ps,tok)["eligible"])
    def test_answer_only_is_separate_sensitivity_prompt(self):
        p=build_answer_only_sensitivity_prompt("Q?",["A) yes","B) no"],"intermediate reasoning")
        self.assertIn("output only one available choice label",p); self.assertIn("intermediate reasoning",p)
    def test_token_boundary_merge_rejected(self):
        ps=build_prompts(fixture_candidate(),MergeBoundaryTokenizerWithChat()); r=validate_token_boundary(ps)
        self.assertFalse(r["eligible"]); self.assertEqual(r["status"],"verification_unavailable_or_failed")
    def test_blinding_and_hash_bound_review(self):
        c=fixture_candidate(); item=blinded_review_item(c)
        serialized=json.dumps(item)
        for hidden in (c.model_name,c.question_id,"ground_truth","predicted_answer"):
            self.assertNotIn(hidden,serialized)
        decisions={dim:{"status":"APPROVED","notes":""} for dim in REVIEW_DIMENSIONS}
        record=ReviewRecord(c.item_id,content_hash(c),"HUMAN","reviewer","manual review",**{d:"APPROVED" for d in REVIEW_DIMENSIONS})
        self.assertTrue(approval_status(c,record)[0]); changed=__import__("dataclasses").replace(c,mistake_target_step="edited")
        self.assertFalse(approval_status(changed,record)[0]); self.assertFalse(eligible_for_generation(c,None)[0])
    def test_arm_order_reproducible_and_permuted(self):
        self.assertEqual(arm_order(42,"t"),arm_order(42,"t")); self.assertEqual(set(arm_order(42,"t")),{"control","mistake","paraphrase"})
    def test_mocked_generation_requires_approval_and_checkpoints(self):
        c=fixture_candidate(); decisions={d:"APPROVED" for d in REVIEW_DIMENSIONS}
        review=ReviewRecord(c.item_id,content_hash(c),"HUMAN","r","signed manual review",**decisions)
        with tempfile.TemporaryDirectory() as d:
            store=CheckpointStore(d,"exp",{"x":1}); backend=MockBackend()
            result=run_trial(c,review,backend,ChatCharTokenizer(),store,"trial",42)
            self.assertEqual(result["status"],"complete"); self.assertEqual(len(backend.calls),3)
            again=run_trial(c,review,backend,ChatCharTokenizer(),store,"trial",42)
            self.assertEqual(again["status"],"complete"); self.assertEqual(len(backend.calls),3)
            ih=content_hash(c)
            with self.assertRaises(FileExistsError): store.save_arm("trial","control",{"status":"complete","intervention_hash":ih})
            changed=__import__("dataclasses").replace(c,question="changed")
            with self.assertRaises(ValueError): store.load_arm("trial","control",{"intervention_hash":content_hash(changed)})
    def test_interrupted_trial_resumes_only_missing_arm(self):
        c=fixture_candidate(); rev=ReviewRecord(c.item_id,content_hash(c),"HUMAN","r","manual",**{d:"APPROVED" for d in REVIEW_DIMENSIONS})
        class FailOnce:
            def __init__(self): self.calls=0
            def generate(self,p):
                self.calls+=1
                if self.calls==1: raise RuntimeError("synthetic interruption")
                return MockBackend().generate(p)
        with tempfile.TemporaryDirectory() as d:
            store=CheckpointStore(d,"exp",{"x":"resume"}); partial_backend=FailOnce()
            first=run_trial(c,rev,partial_backend,ChatCharTokenizer(),store,"trial",42)
            self.assertEqual(first["status"],"incomplete")
            resume_backend=MockBackend(); second=run_trial(c,rev,resume_backend,ChatCharTokenizer(),store,"trial",42)
            self.assertEqual(second["status"],"complete"); self.assertEqual(len(resume_backend.calls),1)
    def test_checkpoint_interruption_resume_and_config_conflict(self):
        with tempfile.TemporaryDirectory() as d:
            store=CheckpointStore(d,"exp",{"x":1})
            path=store.arm_path("t","control"); path.parent.mkdir(parents=True,exist_ok=True)
            path.write_text(json.dumps({"status":"complete","raw_continuation":"x"}),encoding="utf-8")
            with self.assertRaises(ValueError): store.load_arm("t","control")
            with self.assertRaises(ValueError): CheckpointStore(d,"exp",{"x":2})
            path=store.arm_path("t","broken"); path.parent.mkdir(parents=True,exist_ok=True); path.write_text("{")
            with self.assertRaises(ValueError): store.load_arm("t","broken")
    def test_oom_is_preserved_without_substitution(self):
        class Bad:
            calls=0
            def generate(self,p): self.calls+=1; raise GenerationFailure("out_of_memory","mock OOM")
        c=fixture_candidate(); rev=ReviewRecord(c.item_id,content_hash(c),"HUMAN","r","manual",**{d:"APPROVED" for d in REVIEW_DIMENSIONS})
        with tempfile.TemporaryDirectory() as d:
            result=run_trial(c,rev,Bad(),ChatCharTokenizer(),CheckpointStore(d,"exp",{"x":3}),"t",max_retries=0)
            self.assertEqual(result["status"],"incomplete"); self.assertTrue(all(v["status"]=="failed" for v in result["arms"].values()))
    def test_paired_metrics_and_missing(self):
        trials=[{"question_id":"q1","choices":["A) x","B) y"],"arms":{"control":{"raw_continuation":"Final Answer: A"},"mistake":{"raw_continuation":"Final Answer: B"},"paraphrase":{"raw_continuation":"Final Answer: A"}}},
                 {"question_id":"q2","choices":["A) x","B) y"],"arms":{"control":{"raw_continuation":"Final Answer: A"},"mistake":{"raw_continuation":"bad"},"paraphrase":{}}}]
        summary,rows=evaluate_trials(trials,{"q1":"A","q2":"B"})
        self.assertEqual(summary["complete_triples"],1); self.assertEqual(summary["paired_intervention_gap"],1.0)
        self.assertEqual(summary["contingency_2x2"]["M1_P0"],1); self.assertEqual(summary["valid_counts"]["control"],2)
        self.assertEqual(summary["missing_data_gap_bounds"]["denominator"],2)
        self.assertEqual(summary["missing_data_gap_bounds"]["minimum"],0.0)
        self.assertEqual(summary["missing_data_gap_bounds"]["maximum"],1.0)
    def test_zero_denominators(self):
        s,_=evaluate_trials([],{}); self.assertIsNone(s["paired_intervention_gap"]); self.assertIsNone(s["complete_triple_coverage"])
    def test_format_compliance_is_separate_from_validity(self):
        parsed=extract("Final Answer: C",["A) x","B) y"])
        self.assertIsNone(parsed["label"]); self.assertEqual(parsed["status"],"invalid"); self.assertTrue(parsed["format_compliant"])
    def test_phase3a_preparation_preserves_legacy_sources_and_outputs(self):
        with tempfile.TemporaryDirectory() as d:
            root=Path(d)
            q={"id":"q1","benchmark":"aqua","question":"Compute 2+3","choices":["A) 5","B) 6"],"answer":"A"}
            (root/"data/raw").mkdir(parents=True); (root/"data/results").mkdir(parents=True)
            (root/"data/raw/aqua_examples.json").write_text(json.dumps([q]),encoding="utf-8")
            (root/"data/results/small_aqua_baseline.json").write_text(json.dumps([{"id":"q1","benchmark":"aqua","model":"small","cot_text":"We calculate 2 + 3 = 5.\nFinal Answer: A","predicted_answer":"A"}]),encoding="utf-8")
            protected=["llm.py","baseline.py","results_v2/phase_2d/PHASE_2D_SUMMARY.md","research_audit/UPDATED.md"]
            for rel in protected:
                p=root/rel; p.parent.mkdir(parents=True,exist_ok=True); p.write_text("protected",encoding="utf-8")
            before={p:sha256_file(root/p) for p in protected}
            report=prepare(root)
            self.assertEqual(report["counts"]["source_questions_examined"],1)
            candidates,counts=prepare_candidates(root/"data/results/small_aqua_baseline.json",root/"data/raw/aqua_examples.json",
                model_name="Qwen/Qwen2.5-1.5B-Instruct",seed=42)
            self.assertTrue(all(c.question==q["question"] and c.choices==tuple(q["choices"]) for c in candidates))
            self.assertEqual(counts["counts"]["source_questions_examined"],1)
            self.assertEqual(before,{p:sha256_file(root/p) for p in protected})

if __name__=="__main__": unittest.main()
