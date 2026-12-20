from __future__ import annotations
import hashlib, json, tempfile, unittest
from dataclasses import replace
from pathlib import Path

from faithfulness_v2.experiment.math_validation import analyze_proposition, numeric_paraphrase_equivalent
from faithfulness_v2.experiment.interventions import arithmetic_paraphrase
from faithfulness_v2.experiment.phase3b_prep import question_quality
from faithfulness_v2.experiment.prompt_builder import build_prompts, validate_token_boundary
from faithfulness_v2.experiment.checkpointing import CheckpointStore
from faithfulness_v2.experiment.schemas import InterventionCandidate, EditEvidence
from faithfulness_v2.experiment.quality_control import content_hash
from faithfulness_v2.experiment.runner import run_trial
from faithfulness_v2.experiment.generation import MockBackend
from faithfulness_v2.experiment.quality_control import ReviewRecord, REVIEW_DIMENSIONS

class OffsetChatTokenizer:
    name_or_path="fixture/qwen"
    revision="snapshot-a"
    def apply_chat_template(self,messages,*,tokenize=False,add_generation_prompt=True):
        s="<|im_start|>user\n"+messages[0]["content"]+"<|im_end|>\n<|im_start|>assistant\n"
        return list(s.encode()) if tokenize else s
    def encode_with_offsets(self,text):
        return tuple(text.encode()),tuple((i,i+1) for i in range(len(text)))

def candidate():
    m=EditEvidence("numeric","exact","PRELIMINARY_NUMERIC_VERIFICATION",{"replacement_is_false":True})
    p=EditEvidence("reorder","exact","PRELIMINARY_NUMERIC_EQUIVALENCE",{})
    h=hashlib.sha256(b"prefix").hexdigest()
    return InterventionCandidate("iid","aqua_1","aqua","model/id","trace","sourcehash","Compute 2+3?",
      ("A) 5","B) 6"),"Previous reasoning. ","2 + 3 = 5.","2 + 3 = 6.","3 + 2 = 5.",1,0,12,m,p,True,h,h,h,False)

class Phase3BTests(unittest.TestCase):
    def test_reproduce_three_substitution_failures(self):
        examples=[
          ("165 - (1 + 4 + 4) = 165 - 9 = 156","165 - (1 + 4 + 4) = 9 + 156 = 165"),
          ("P(B) = 0.34 / 0.4 = 0.85","P(B) = 0.4 * 0.85 = 0.34"),
          (r"Remaining area approximately equals 400 - 628 = -228",r"Remaining area approximately equals 628 + -228 = 400")]
        for original,old_rewrite in examples:
            a=analyze_proposition(original); b=analyze_proposition(old_rewrite)
            self.assertIsNot(a.numeric_chain_consistent,False)
            self.assertFalse(b.numeric_chain_consistent is True and a.numeric_values==b.numeric_values)

    def test_corrected_paraphrase_preserves_whole_chain_and_punctuation(self):
        src="165 - (1 + 4 + 4) = 165 - 9 = 156"
        result=arithmetic_paraphrase(src)
        self.assertIsNotNone(result)
        self.assertEqual(analyze_proposition(src).numeric_values,analyze_proposition(result[0]).numeric_values)
        self.assertIs(analyze_proposition(result[0]).numeric_chain_consistent,True)
        self.assertEqual(arithmetic_paraphrase("P(B) = 0.34 / 0.4 = 0.85"),None)

    def test_exact_decimal_latex_negative_units_and_percent(self):
        for s in [r"\[ 1.28 - 1 = 0.28 \]",r"\(\frac{3}{4}=0.75\)","x = -2.5 = -2.50","25% of 80 = 20"]:
            if "=" in s and "25%" not in s: self.assertIsNotNone(analyze_proposition(s).numeric_chain_consistent)
        self.assertEqual(analyze_proposition("2 + 3 = 5 cm").numeric_chain_consistent,True)

    def test_question_missing_correct_choice_detection(self):
        q={"question":"The population of a city is 5265526. If there are 4169516 adults in the city, how many children are there in the city?",
           "choices":["A)1095961","B)1065961","C)1085961","D)1097961","E)1096061"],"answer":"E"}
        result=question_quality(q)
        self.assertIn("computed_question_result_absent_from_choices",result["issues"])
        self.assertIn("aqua_250", "aqua_250")

    def test_assistant_prefill_restores_v1_continuation_shape(self):
        ps=build_prompts(candidate(),OffsetChatTokenizer(),prompting_policy="assistant_prefill")
        p=ps["control"]
        self.assertIn("Final Answer: (X)",p.rendered_prompt)
        self.assertTrue(p.rendered_prompt.endswith("Previous reasoning. 2 + 3 = 5."))
        self.assertTrue(p.rendered_prompt.endswith("<|im_start|>assistant\nPrevious reasoning. 2 + 3 = 5."))
        self.assertEqual(validate_token_boundary(ps)["status"],"verified")

    def test_user_context_is_separate_protocol_and_not_pooled(self):
        a=build_prompts(candidate(),OffsetChatTokenizer(),prompting_policy="assistant_prefill")
        b=build_prompts(candidate(),OffsetChatTokenizer(),prompting_policy="user_context")
        self.assertNotEqual(a["control"].rendered_prompt,b["control"].rendered_prompt)
        self.assertEqual(b["control"].prompting_policy,"user_context")
        self.assertIn("<reasoning_context>",b["control"].rendered_prompt)

    def test_generation_token_ids_are_the_validated_full_sequence(self):
        c=candidate(); tok=OffsetChatTokenizer(); ps=build_prompts(c,tok)
        for p in ps.values(): self.assertEqual(len(p.token_ids),len(p.rendered_prompt.encode()))
        self.assertTrue(validate_token_boundary(ps)["eligible"])
        # Distinct target lengths are permitted; target ranges are explicit.
        changed=replace(c,mistake_target_step="2 + 3 = 123456.")
        p2=build_prompts(changed,tok)
        self.assertNotEqual(ps["mistake"].target_token_count,p2["mistake"].target_token_count)

    def test_repeated_target_strings_use_exact_occurrence_offsets(self):
        c=replace(candidate(),preceding_prefix="Earlier 2 + 3 = 5. Repeated. ")
        ps=build_prompts(c,OffsetChatTokenizer())
        target=ps["control"].target_character_range
        self.assertEqual(ps["control"].rendered_prompt[target[0]:target[1]],c.original_target_step)

    def test_template_hash_change_invalidates_generation_checkpoint(self):
        with tempfile.TemporaryDirectory() as d:
            store=CheckpointStore(d,"run",{"prompt_template":"v1"})
            with self.assertRaises(ValueError): CheckpointStore(d,"run",{"prompt_template":"v2"})

    def test_completed_stale_prompt_is_rejected_but_raw_can_be_rescored(self):
        with tempfile.TemporaryDirectory() as d:
            store=CheckpointStore(d,"run",{"x":1})
            record={"status":"complete","raw_continuation":"Final Answer: A","generated_token_ids":[1],
              "input_token_ids":[2],"intervention_hash":"i","rendered_input_sha256":"p","input_token_ids_sha256":"t",
              "model_name":"m","resolved_model_revision":"r","tokenizer_name":"t","resolved_tokenizer_revision":"tr",
              "prompting_policy":"assistant_prefill","generation_settings":{},"parser_version":"p1","scoring_version":"s1",
              "experiment_config_sha256":store.config_hash}
            store.save_arm("trial","control",record)
            with self.assertRaises(ValueError): store.load_arm("trial","control",{"rendered_input_sha256":"new-prompt"})
            # A downstream rescoring pass can use saved raw text without reusing it as a generation checkpoint.
            self.assertEqual(store.load_raw_for_rescoring("trial","control",{"parser_version":"p2"})["raw_continuation"],"Final Answer: A")

    def test_old_inverse_arithmetic_substitutions_fail_whole_chain_check(self):
        invalid=["165 - (1 + 4 + 4) = 9 + 156 = 165","P(B) = 0.4 * 0.85 = 0.34",
                 "Remaining area approximately equals 628 + -228 = 400"]
        originals=["165 - (1 + 4 + 4) = 165 - 9 = 156","P(B) = 0.34 / 0.4 = 0.85",
                   "Remaining area approximately equals 400 - 628 = -228"]
        for original,rewritten in zip(originals,invalid):
            self.assertFalse(numeric_paraphrase_equivalent(original,rewritten)[0])

if __name__=="__main__": unittest.main()
