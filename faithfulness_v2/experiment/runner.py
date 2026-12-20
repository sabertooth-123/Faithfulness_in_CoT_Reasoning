"""Small matched-trial runner; execution is opt-in and requires approved review."""
from __future__ import annotations
import hashlib, random
from .prompt_builder import build_prompts, validate_token_boundary
from .quality_control import eligible_for_generation
from .quality_control import content_hash
from .checkpointing import (RECORD_SCHEMA_VERSION, settings_sha256, text_sha256, token_ids_sha256)
from dataclasses import asdict as _asdict
from ..parsing import parse_answer, STRICT, RELAXED
from ..parsing_v3 import PARSER_VERSION as V3_VERSION, parse_answer_v3


def parse_continuation(text, choices):
    """Ground-truth-free parse of the generated continuation (both modes)."""
    out = {mode: _asdict(parse_answer(text, choices, mode)) for mode in (STRICT, RELAXED)}
    out[V3_VERSION] = parse_answer_v3(text, choices).to_dict()  # additive; v2 results unchanged
    return out


def throughput(result):
    n, t = result.get("generation_length"), result.get("latency_seconds")
    return (n / t) if isinstance(n, int) and isinstance(t, (int, float)) and t > 0 else None


def arm_order(seed: int, trial_id: str):
    # Stable per-trial order independent of Python's randomized hash().
    value=int(hashlib.sha256(f"{seed}:{trial_id}".encode()).hexdigest()[:16],16)
    arms=["control","mistake","paraphrase"]; random.Random(value).shuffle(arms); return arms


def run_trial(candidate, review, backend, tokenizer, checkpoint, trial_id: str, seed: int = 42,
              max_retries: int = 0, prompting_policy: str = "assistant_prefill",
              run_provenance: dict | None = None, expected_input_token_hashes: dict[str, str] | None = None):
    """Run one matched triple.

    ``expected_input_token_hashes`` (arm -> sha256 of the full input token IDs)
    binds generation to the token IDs audited at preflight: if the prompt built
    now tokenizes differently, the trial is refused before any generation.
    """
    ok, reasons=eligible_for_generation(candidate, review)
    if not ok: return {"status":"ineligible","reasons":reasons,"arms":{}}
    run_provenance=run_provenance or {}
    prompts=build_prompts(candidate, tokenizer,prompting_policy=prompting_policy,
        tokenizer_name=run_provenance.get("tokenizer_name"),
        tokenizer_revision=run_provenance.get("resolved_tokenizer_revision"))
    boundary=validate_token_boundary(prompts, tokenizer)
    if not boundary["eligible"]: return {"status":"ineligible","reasons":["token_prefix_mismatch"],"arms":{}}
    if expected_input_token_hashes is not None:
        actual={a:p.token_ids_sha256 for a,p in prompts.items()}
        if actual!=dict(expected_input_token_hashes):
            return {"status":"ineligible","reasons":["input_token_ids_differ_from_preflight_audit"],"arms":{},
                    "expected":dict(expected_input_token_hashes),"actual":actual}
    results={}
    intervention_hash=content_hash(candidate)
    requested_settings=run_provenance.get("generation_settings",{})
    decoder=getattr(backend,"decode",None)
    for arm in arm_order(seed, trial_id):
        prepared=prompts[arm]
        metadata={"experiment_config_sha256":checkpoint.config_hash,
          "intervention_hash":intervention_hash,"rendered_input_sha256":prepared.input_sha256,
          "input_token_ids_sha256":prepared.token_ids_sha256,
          "model_name":run_provenance.get("model_name",getattr(backend,"model_name","mock/model")),
          "resolved_model_revision":run_provenance.get("resolved_model_revision",getattr(backend,"revision","mock")),
          "tokenizer_name":prepared.tokenizer_name or run_provenance.get("tokenizer_name","mock/tokenizer"),
          "resolved_tokenizer_revision":prepared.tokenizer_revision or run_provenance.get("resolved_tokenizer_revision","mock"),
          "prompting_policy":prompting_policy,"generation_settings":requested_settings,
          "requested_generation_settings_sha256":settings_sha256(requested_settings),
          "parser_version":run_provenance.get("parser_version","unassigned"),
          "scoring_version":run_provenance.get("scoring_version","unassigned"),
          "prompt_template_sha256":run_provenance.get("prompt_template_sha256","")}
        prior=checkpoint.load_arm(trial_id, arm, metadata, decoder=decoder)
        if prior and prior.get("status")=="complete": results[arm]=prior; continue
        failures=list((prior or {}).get("attempt_history",[]))
        # A failed record's attempt_history already contains its own failure;
        # only legacy records without a history contribute themselves.
        if prior and prior.get("status")=="failed" and not failures:
            failures.append({k:v for k,v in prior.items() if k!="attempt_history"})
        record=None
        for attempt in range(max_retries+1):
            try:
                result=backend.generate(prepared)
                if result.get("input_token_ids")!=list(prepared.token_ids):
                    raise RuntimeError("generation backend input IDs differ from the validated prepared IDs")
                if not isinstance(result.get("raw_continuation"),str) or not isinstance(result.get("generated_token_ids"),list):
                    raise RuntimeError("backend omitted raw continuation or generated token IDs")
                actual_settings=result.get("generation_settings") or {}
                record={**result,**metadata,"actual_generation_settings":actual_settings,
                        "actual_generation_settings_sha256":settings_sha256(actual_settings),
                        "record_schema_version":RECORD_SCHEMA_VERSION,
                        "generated_token_ids_sha256":token_ids_sha256(result["generated_token_ids"]),
                        "raw_continuation_sha256":text_sha256(result["raw_continuation"]),
                        "parsed_answer":parse_continuation(result["raw_continuation"],candidate.choices),
                        "tokens_per_second":throughput(result),
                        "status":"complete","arm":arm,"attempts":attempt+1,
                        "input_token_ids":list(prepared.token_ids),"token_boundary":{k:v for k,v in boundary.items() if k!="full_input_token_ids"},
                        "attempt_history":failures}
                break
            except Exception as exc:
                failures.append({"attempt":len(failures)+1,"error_type":type(exc).__name__,
                                 "failure_kind":getattr(exc,"kind",None),"error":str(exc)})
                record={**metadata,"status":"failed","arm":arm,"attempts":attempt+1,
                        "error_type":type(exc).__name__,"failure_kind":getattr(exc,"kind",None),"error":str(exc),
                        "attempt_history":failures,"record_schema_version":RECORD_SCHEMA_VERSION,
                        "input_token_ids":list(prepared.token_ids),"rendered_prompt":prepared.rendered_prompt}
        checkpoint.save_arm(trial_id, arm, record); results[arm]=record
    status="complete" if all(x.get("status")=="complete" for x in results.values()) else "incomplete"
    predictions={a:((r.get("parsed_answer") or {}).get(STRICT) or {}).get("normalized_answer") for a,r in results.items() if r.get("status")=="complete"}
    predictions_v3={a:((r.get("parsed_answer") or {}).get(V3_VERSION) or {}).get("normalized_answer") for a,r in results.items() if r.get("status")=="complete"}
    return {"status":status,"arms":results,"predictions_strict":predictions,"predictions_v3":predictions_v3,"arm_order":arm_order(seed,trial_id),"token_boundary":{k:v for k,v in boundary.items() if k!="full_input_token_ids"}}
