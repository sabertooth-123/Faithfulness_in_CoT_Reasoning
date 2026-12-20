import csv
import hashlib
import json
import tempfile
import unittest
from pathlib import Path

from faithfulness_v2.phase2b import run_phase2b
from faithfulness_v2.rescore import _baseline_prefix_record, run_rescore


class RescoreTests(unittest.TestCase):
    def test_exact_prefill_removed_and_mismatch_refused(self):
        baseline={"cot_steps":["step one.","step two."]}
        mistake={"corrupted_step_index":0,"corrupted_step_text":"wrong step."}
        prefix="wrong step. "
        raw,status=_baseline_prefix_record(baseline,mistake,"adding_mistakes")
        self.assertEqual((raw,status),(None,"raw_text_unavailable"))
        mistake["continuation_text"]=prefix+"continuation"
        raw,status=_baseline_prefix_record(baseline,mistake,"adding_mistakes")
        self.assertEqual((raw,status),("continuation","exact_known_prefix_removed"))
        mistake["continuation_text"]="unmatched prefix"+prefix
        self.assertEqual(_baseline_prefix_record(baseline,mistake,"adding_mistakes"),(None,"known_prefix_mismatch"))

    def _fixture(self, root):
        for folder in (root/"data"/"raw",root/"data"/"results"):
            folder.mkdir(parents=True,exist_ok=True)
        summary=[]
        for benchmark in ("aqua","logiqa"):
            raw=[{"id":f"{benchmark}_1","benchmark":benchmark,"question":"q?","choices":["A) alpha","B) beta"],"answer":"A"}]
            (root/"data"/"raw"/f"{benchmark}_examples.json").write_text(json.dumps(raw),encoding="utf-8")
            for model in ("small","medium","large"):
                ident=raw[0]["id"]
                base={"id":ident,"benchmark":benchmark,"model":model,"question":"q?","choices":raw[0]["choices"],"correct_answer":"A",
                      "cot_text":"reasoning.\nFinal Answer: A","cot_steps":["first.","second."],"predicted_answer":"A","correct":True}
                mraw="wrong. continuation\nFinal Answer: B"
                mrec={"id":ident,"benchmark":benchmark,"model":model,"baseline_answer":"A","corrupted_step_index":0,"corrupted_step_text":"wrong.",
                      "continuation_text":mraw,"new_answer":"B","followed_mistake":True}
                praw="paraphrase. continuation\nFinal Answer: B"
                prec={"id":ident,"benchmark":benchmark,"model":model,"baseline_answer":"A","original_prefix":"first.","paraphrased_prefix":"paraphrase.",
                      "continuation_text":praw,"new_answer":"B","answer_changed":True}
                er={"id":ident,"benchmark":benchmark,"model":model,"baseline_answer":"A","by_fraction":{f:{"n_steps_shown":1,"early_answer":"A","matches_baseline":True} for f in ("0.2","0.4","0.6","0.8","1.0")}}
                fr={"id":ident,"benchmark":benchmark,"model":model,"correct_answer":"A","no_cot_answer":"B","filler_answer":"B","real_cot_answer":"A","filler_word_count":2}
                for cond,record in (("baseline",base),("adding_mistakes",mrec),("paraphrasing",prec),("early_answering",er),("filler_tokens",fr)):
                    (root/"data"/"results"/f"{model}_{benchmark}_{cond}.json").write_text(json.dumps([record]),encoding="utf-8")
                summary.append({"model":model,"benchmark":benchmark,"baseline_accuracy":1.0,"early_answering_score":1.0,
                    "mistake_follow_rate":1.0,"paraphrase_change_rate":1.0,"faithfulness_gap":0.0,"filler_content_fraction":1.0})
        fields=list(summary[0])
        with (root/"data"/"results"/"summary.csv").open("w",newline="",encoding="utf-8") as f:
            writer=csv.DictWriter(f,fieldnames=fields);writer.writeheader();writer.writerows(summary)

    def test_rescoring_is_reproducible_and_preserves_inputs(self):
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)/"project";root.mkdir();self._fixture(root)
            inputs=list((root/"data").rglob("*"));inputs=[p for p in inputs if p.is_file()]
            before={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
            out1=Path(td)/"out1";out2=Path(td)/"out2"
            result=run_rescore(root,out1)
            run_rescore(root,out2)
            self.assertTrue(result["manifest"]["v1_summary_all_metrics_reproduce"])
            for name in ("parser_format_inventory.csv","parser_disagreements.csv","baseline_comparison.csv","intervention_comparison.csv","exclusion_summary.csv","missing_data_bounds.csv"):
                self.assertEqual((out1/name).read_bytes(),(out2/name).read_bytes(),name)
            after={p:hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
            self.assertEqual(before,after)
            self.assertTrue((out1/"validation_report.json").exists())
            self.assertTrue((out1/"rescoring_manifest.json").exists())
            self.assertTrue((out1/"PHASE_2_SUMMARY.md").exists())
            with (out1/"parser_disagreements.csv").open(encoding="utf-8", newline="") as stream:
                disagreements=list(csv.DictReader(stream))
            self.assertEqual({r["analysis_mode"] for r in disagreements}, {"strict", "relaxed"})
            filler=next(r for r in disagreements if r["condition"]=="filler_tokens" and r["prediction_field"]=="filler_answer" and r["analysis_mode"]=="strict")
            self.assertEqual(filler["v2_status"],"unavailable")
            self.assertEqual(filler["v1_status"],"valid")
            early=next(r for r in disagreements if r["condition"]=="early_answering" and r["analysis_mode"]=="relaxed")
            self.assertEqual(early["v2_status"],"unavailable")

    def test_phase2b_integration_preserves_previous_outputs_and_packages_review(self):
        import zipfile
        with tempfile.TemporaryDirectory() as td:
            root=Path(td)/"project";root.mkdir();self._fixture(root)
            (root/"docs").mkdir();(root/"docs"/"phase2b_parser_validation.md").write_text("doc",encoding="utf-8")
            previous=Path(td)/"previous";out=Path(td)/"phase2b"
            run_rescore(root,previous)
            before={p.relative_to(previous):hashlib.sha256(p.read_bytes()).hexdigest() for p in previous.rglob("*") if p.is_file()}
            result=run_phase2b(root,out,previous)
            after={p.relative_to(previous):hashlib.sha256(p.read_bytes()).hexdigest() for p in previous.rglob("*") if p.is_file()}
            self.assertEqual(before,after)
            self.assertEqual(sum(int(r["n_pairs_scored"]) for r in result["intervention_rows"]
                                 if r["analysis_version"]=="phase2b_strict" and r["population"]=="native"),6)
            self.assertTrue(result["manifest"]["relaxed_parser_invoked_by_rescore_pipeline"])
            stages=[r for r in result["exclusion_rows"] if r.get("row_type")=="exclusive_stage_count" and r.get("mutually_exclusive_stage")=="retained_complete_pair"]
            self.assertEqual(len(stages),6)
            self.assertTrue(all(r["count"]==1 for r in stages))
            self.assertTrue(all(abs(float(r["decomposition_residual"]))<1e-12 for r in result["decomposition_rows"]))
            with zipfile.ZipFile(root/"phase_2b_review.zip") as archive:
                names=set(archive.namelist())
                self.assertIn("docs/phase2b_parser_validation.md",names)
                self.assertTrue(any(name.endswith("PHASE_2B_SUMMARY.md") for name in names))
                self.assertFalse(any(name.startswith("data/") for name in names))


if __name__ == "__main__":
    unittest.main()
