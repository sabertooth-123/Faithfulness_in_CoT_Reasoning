"""Baseline trace provenance adapters; historical and fresh sources stay separate."""
from __future__ import annotations
import json
from pathlib import Path
from .sampling import sha256_file
from .schemas import BaselineTrace

def historical_trace(path: str | Path, question_id: str, *, benchmark: str, model_name: str, model_key: str | None = None) -> BaselineTrace:
    path=Path(path); rows=json.loads(path.read_text(encoding="utf-8"))
    matches=[r for r in rows if r.get("id")==question_id]
    if len(matches)!=1: raise ValueError(f"expected exactly one historical baseline for {question_id}, found {len(matches)}")
    row=matches[0]
    if row.get("benchmark") != benchmark: raise ValueError("historical baseline benchmark mismatch")
    if model_key is not None and row.get("model") != model_key: raise ValueError("historical baseline model mismatch")
    raw=row.get("cot_text")
    if not isinstance(raw,str): raise ValueError("historical raw completion unavailable")
    return BaselineTrace(question_id,benchmark,model_name,"historical_revision_unrecorded",raw,raw,
       row.get("predicted_answer"),{"source_schema":"legacy_baseline_json"},"historical_reuse",
       str(path),sha256_file(path),(),None,None,{})

def fresh_trace(question_id: str, benchmark: str, model_name: str, model_revision: str,
                generation: dict, source_path: str, source_sha256: str) -> BaselineTrace:
    if generation.get("status") != "complete": raise ValueError("fresh baseline generation must be complete")
    raw=generation.get("raw_continuation")
    if not isinstance(raw,str): raise ValueError("fresh baseline raw continuation missing")
    return BaselineTrace(question_id,benchmark,model_name,model_revision,raw,raw,None,
       {k:v for k,v in generation.items() if k not in {"raw_continuation","generated_token_ids","input_token_ids"}},
       "fresh_generation",source_path,source_sha256,tuple(generation.get("generated_token_ids",())),
       generation.get("stop_reason"),generation.get("generation_length"),
       {"latency_seconds":float(generation.get("latency_seconds",0.0))})
