"""Read-only local tokenizer/model environment and token-boundary preflight."""
from __future__ import annotations
import importlib.metadata as md, json, os, platform
from pathlib import Path

MODEL="Qwen/Qwen2.5-1.5B-Instruct"
REVISION="989aa7980e4cf806f80c7fef2b1adb7bc71aa306"

def _version(name):
    try: return md.version(name)
    except md.PackageNotFoundError: return None

def run_preflight(root: str|Path, out: str|Path):
    root=Path(root); out=Path(out); out.mkdir(parents=True,exist_ok=True)
    cache=Path(os.environ.get("HF_HOME",Path.home()/".cache/huggingface"))/"hub"/"models--Qwen--Qwen2.5-1.5B-Instruct"
    snapshot=cache/"snapshots"/REVISION
    required=["config.json","tokenizer.json","tokenizer_config.json","vocab.json","merges.txt"]
    model_files={name:{"available":(snapshot/name).is_file(),"bytes":(snapshot/name).stat().st_size if (snapshot/name).is_file() else None} for name in required}
    weight_files=[p for p in (snapshot/"model.safetensors",snapshot/"model.safetensors.index.json") if p.is_file()]
    tokenizer_status={"snapshot_available":snapshot.is_dir(),"revision":REVISION,"model":MODEL,
      "files":model_files,"weight_file_present":bool(weight_files),"weights_opened":False,
      "auto_tokenizer_load":"not_attempted","tokenizer_api_error":None}
    try:
        from transformers import AutoTokenizer
        tok=AutoTokenizer.from_pretrained(MODEL,revision=REVISION,local_files_only=True,trust_remote_code=False)
        tokenizer_status["auto_tokenizer_load"]="loaded_local_only"
        tokenizer_status["tokenizer_class"]=type(tok).__name__
        from .prompt_builder import build_prompts,validate_token_boundary
        from .candidate_prep import prepare_candidates
        from .schemas import InterventionCandidate
        from .schemas import EditEvidence
        candidates,prep=prepare_candidates(root/"data/results/small_aqua_baseline.json",root/"data/raw/aqua_examples.json",model_name=MODEL,seed=42)
        reports=[]
        for c in candidates:
            ps=build_prompts(c,tok,prompting_policy="assistant_prefill",tokenizer_name=MODEL,tokenizer_revision=REVISION)
            b=validate_token_boundary(ps)
            reports.append({"question_id":c.question_id,"eligible":b["eligible"],"status":b["status"],
              "arm_status":b.get("arm_status"),
              "arm_target_token_counts":b.get("target_token_counts"),"boundary_overlap":b.get("boundary_overlap"),
              "rendered_input_hashes":b.get("rendered_input_hashes")})
        tokenizer_status["candidate_boundary_results"]=reports
    except Exception as exc:
        tokenizer_status["auto_tokenizer_load"]="failed_local_only"
        tokenizer_status["tokenizer_api_error"]=f"{type(exc).__name__}: {exc}"
        # Transformers/HF Hub may fail to import as a stack. Tokenizer JSON is
        # independently opened with tokenizers only (never model weights).
        try:
            from .local_tokenizer import CachedTokenizerAdapter
            from .prompt_builder import build_prompts,validate_token_boundary
            from .candidate_prep import prepare_candidates
            tok=CachedTokenizerAdapter(snapshot,MODEL,REVISION)
            candidates,prep=prepare_candidates(root/"data/results/small_aqua_baseline.json",root/"data/raw/aqua_examples.json",model_name=MODEL,seed=42)
            reports=[]
            for c in candidates:
                ps=build_prompts(c,tok,prompting_policy="assistant_prefill",tokenizer_name=MODEL,tokenizer_revision=REVISION)
                b=validate_token_boundary(ps)
                reports.append({"question_id":c.question_id,"eligible":b["eligible"],"status":b["status"],
                  "arm_status":b.get("arm_status"),
                  "arm_target_token_counts":b.get("target_token_counts"),"target_token_ranges":b.get("target_token_ranges"),
                  "boundary_overlap":b.get("boundary_overlap"),"rendered_input_hashes":b.get("rendered_input_hashes"),
                  "shared_prefix_token_length":b.get("shared_prefix_token_length")})
            tokenizer_status.update({"low_level_tokenizer_json_validation":"completed","tokenizer_class":"tokenizers.Tokenizer via read-only adapter",
              "candidate_boundary_results":reports,"candidate_builder_counts":prep["counts"],
              "limitation":"HF AutoTokenizer integration was not validated; low-level cached tokenizer.json and stored Jinja template were used."})
        except Exception as low_exc:
            tokenizer_status["low_level_tokenizer_json_validation"]="failed"
            tokenizer_status["low_level_tokenizer_error"]=f"{type(low_exc).__name__}: {low_exc}"
    env={"python":platform.python_version(),"platform":platform.platform(),
      "torch":_version("torch"),"transformers":_version("transformers"),"huggingface_hub":_version("huggingface-hub"),
      "tokenizers":_version("tokenizers"),"jinja2":_version("jinja2"),"bitsandbytes":_version("bitsandbytes"),
      "cuda_available":False,"cuda_check":"torch.cuda.is_available() queried without loading model weights"}
    try:
        import torch
        env["cuda_available"]=bool(torch.cuda.is_available())
        env["torch_cuda_build"]=torch.version.cuda
        env["gpu_names"]=[torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]
    except Exception as exc: env["cuda_query_error"]=f"{type(exc).__name__}: {exc}"
    (out/"tokenizer_preflight.json").write_text(json.dumps(tokenizer_status,indent=2),encoding="utf-8")
    (out/"environment_preflight.json").write_text(json.dumps(env,indent=2),encoding="utf-8")
    return tokenizer_status,env
