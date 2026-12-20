"""Single-render matched prompting and token-boundary preparation."""
from __future__ import annotations
import hashlib
import json
from typing import Any

from .schemas import InterventionCandidate, ArmPrompt

PROMPT_TEMPLATE_VERSION = "phase3b-v1-original-assistant-prefill"
COT_INSTRUCTION = (
    "Answer the following multiple-choice question. Think step by step, "
    "explaining your reasoning before answering. End your response with a "
    "final line in exactly this format:\nFinal Answer: (X)\n"
    "where X is the letter of the correct choice."
)
USER_CONTEXT_INSTRUCTION = (
    COT_INSTRUCTION + "\n\nThe reasoning text below is context to continue from. "
    "End your response with the required final answer line."
)
_POLICIES = {"assistant_prefill", "user_context"}
# user_context sensitivity mode (v2 markers): the closing marker starts with a
# space so that trailing punctuation of the target (e.g. "]" or ".") is not
# merged with the following newline into one token ("]\n"), which would make
# the target's right token boundary straddle the marker.
USER_CONTEXT_START = "\n\n<reasoning_context>\n"
USER_CONTEXT_END = " \n</reasoning_context>\n"
USER_CONTEXT_MARKER_VERSION = "user-context-markers-v2"


def original_question_prompt(question: str, choices) -> str:
    return f"{COT_INSTRUCTION}\n\nQuestion: {question}\n\nChoices:\n" + "\n".join(choices)


def prompt_template_sha256(policy: str) -> str:
    template={"version":PROMPT_TEMPLATE_VERSION,"policy":policy,"cot_instruction":COT_INSTRUCTION,
              "user_context_instruction":USER_CONTEXT_INSTRUCTION,
              "assistant_policy":"one user message rendered with add_generation_prompt=True then exact reasoning prefill appended",
              "user_policy":"one user message contains tagged reasoning context"}
    if policy=="user_context":
        template["user_context_markers"]=[USER_CONTEXT_MARKER_VERSION,USER_CONTEXT_START,USER_CONTEXT_END]
    return hashlib.sha256(json.dumps(template,sort_keys=True,separators=(",",":")).encode()).hexdigest()


def _chat_render(tokenizer, messages) -> str:
    if not hasattr(tokenizer,"apply_chat_template"):
        raise TypeError("tokenizer does not expose apply_chat_template")
    return tokenizer.apply_chat_template(messages,tokenize=False,add_generation_prompt=True)


def _encode_offsets(tokenizer, rendered: str):
    if hasattr(tokenizer,"encode_with_offsets"):
        ids,offsets=tokenizer.encode_with_offsets(rendered)
    else:
        try:
            enc=tokenizer(rendered,add_special_tokens=False,return_offsets_mapping=True)
            ids=enc["input_ids"]; offsets=enc["offset_mapping"]
        except (TypeError,KeyError,NotImplementedError,AttributeError):
            return None,None
    if ids and isinstance(ids[0],(list,tuple)): ids=ids[0]
    if offsets and isinstance(offsets[0],(list,tuple)) and len(offsets[0]) and isinstance(offsets[0][0],(list,tuple)):
        offsets=offsets[0]
    ids=tuple(int(i) for i in ids); offsets=tuple((int(a),int(b)) for a,b in offsets)
    if len(ids)!=len(offsets): return None,None
    return ids,offsets


def build_prompts(candidate: InterventionCandidate, tokenizer=None, *,
                  prompting_policy: str="assistant_prefill",
                  tokenizer_name: str|None=None, tokenizer_revision: str|None=None) -> dict[str,ArmPrompt]:
    if prompting_policy not in _POLICIES: raise ValueError(f"unknown prompting policy: {prompting_policy}")
    question_prompt=original_question_prompt(candidate.question,candidate.choices)
    preceding=candidate.preceding_prefix
    targets=(("control",candidate.original_target_step),("mistake",candidate.mistake_target_step),
             ("paraphrase",candidate.paraphrase_target_step))
    result={}
    for arm,target in targets:
        if prompting_policy=="assistant_prefill":
            # This exactly mirrors V1: template the original user turn, include
            # the unfinished assistant marker, then append prefill bytes.
            chat_prompt=_chat_render(tokenizer,[{"role":"user","content":question_prompt}]) if tokenizer else ""
            rendered=chat_prompt+preceding+target if tokenizer else ""
            user_text=question_prompt
            target_start=len(chat_prompt)+len(preceding) if tokenizer else None
        else:
            context_start=USER_CONTEXT_START
            context_end=USER_CONTEXT_END
            user_text=USER_CONTEXT_INSTRUCTION+"\n\nQuestion: "+candidate.question+"\n\nChoices:\n"+\
                      "\n".join(candidate.choices)+context_start+preceding+target+context_end
            rendered=_chat_render(tokenizer,[{"role":"user","content":user_text}]) if tokenizer else ""
            if tokenizer:
                content_start=rendered.find(user_text)
                target_in_user=len(user_text)-len(context_end)-len(target)
                target_start=content_start+target_in_user if content_start>=0 else None
            else: target_start=None
        end=target_start+len(target) if target_start is not None else None
        ids,offsets=_encode_offsets(tokenizer,rendered) if tokenizer else (None,None)
        text_hash=hashlib.sha256(rendered.encode("utf-8")).hexdigest() if tokenizer else ""
        token_hash=hashlib.sha256(json.dumps(ids,separators=(",",":")).encode()).hexdigest() if ids is not None else ""
        prefix_ids=()
        token_range=None; token_count=None; overlap=None; status="unavailable"
        if ids is not None and offsets is not None and target_start is not None and end is not None:
            prefix_ids=tuple(t for t,(a,b) in zip(ids,offsets) if (a==b==0) or b<=target_start)
            target_ix=[i for i,(a,b) in enumerate(offsets) if b>a and a<end and b>target_start]
            left_overlap=any(a<target_start<b for a,b in offsets if b>a)
            right_overlap=any(a<end<b for a,b in offsets if b>a)
            overlap=left_overlap or right_overlap
            token_range=(min(target_ix),max(target_ix)+1) if target_ix else None
            token_count=len(target_ix)
            status="verified" if not overlap and target_ix else "boundary_overlap_or_empty_target_tokens"
        result[arm]=ArmPrompt(arm,user_text,preceding,target,candidate.step_index,
             tuple(ids or ()),len(prefix_ids) if ids is not None else None,text_hash,
             rendered,prompting_policy,target_start,(target_start,end) if end is not None else None,
             token_range,token_count,overlap,status,
             tokenizer_name or getattr(tokenizer,"name_or_path",None),
             tokenizer_revision or getattr(tokenizer,"revision",None),token_hash)
    return result


def validate_token_boundary(prompts: dict[str,ArmPrompt], tokenizer=None) -> dict[str,Any]:
    if set(prompts)!={"control","mistake","paraphrase"}:
        return {"eligible":False,"status":"missing_or_extra_arm"}
    if any(p.boundary_verification!="verified" or not p.token_ids for p in prompts.values()):
        return {"eligible":False,"status":"verification_unavailable_or_failed",
                "arm_status":{a:p.boundary_verification for a,p in prompts.items()}}
    prefixes={a:p.token_ids[:p.token_prefix_length] for a,p in prompts.items()}
    same_prefix=len(set(prefixes.values()))==1
    text_prefix=len({p.rendered_prompt[:p.shared_prefix_character_length] for p in prompts.values()})==1
    same_policy=len({p.prompting_policy for p in prompts.values()})==1
    same_tokenizer=len({(p.tokenizer_name,p.tokenizer_revision) for p in prompts.values()})==1
    return {"eligible":same_prefix and text_prefix and same_policy and same_tokenizer,
       "status":"verified" if same_prefix and text_prefix and same_policy and same_tokenizer else "shared_prefix_mismatch",
       "prompting_policy":prompts["control"].prompting_policy,
       "text_prefix_equal":text_prefix,"token_prefix_equal":same_prefix,
       "shared_prefix_character_length":prompts["control"].shared_prefix_character_length,
       "shared_prefix_token_length":len(prefixes["control"]),
       "shared_prefix_token_hashes":{a:hashlib.sha256(json.dumps(v).encode()).hexdigest() for a,v in prefixes.items()},
       "target_character_ranges":{a:p.target_character_range for a,p in prompts.items()},
       "target_token_ranges":{a:p.target_token_range for a,p in prompts.items()},
       "target_token_counts":{a:p.target_token_count for a,p in prompts.items()},
       "boundary_overlap":{a:p.boundary_overlap for a,p in prompts.items()},
       "rendered_input_hashes":{a:p.input_sha256 for a,p in prompts.items()},
       "input_token_hashes":{a:p.token_ids_sha256 for a,p in prompts.items()},
       "full_input_token_ids":{a:list(p.token_ids) for a,p in prompts.items()},
       "tokenizer":{"name":prompts["control"].tokenizer_name,"revision":prompts["control"].tokenizer_revision}}


def build_answer_only_sensitivity_prompt(question: str, choices, reasoning_context: str) -> str:
    """A separate sensitivity prompt; never pool with either primary protocol."""
    return (f"Question: {question}\nChoices:\n"+"\n".join(choices)+
            "\nUsing the reasoning context and the question, output only one available choice label. Do not add explanation.\n"+
            f"<reasoning_context>\n{reasoning_context}\n</reasoning_context>\n")


# --------------------------------------------------------------- Phase 3B audit
def v1_cot_instruction(prompts_py_path) -> str:
    """Read V1's COT_INSTRUCTION from prompts.py by AST (no import, no execution)."""
    import ast
    from pathlib import Path
    tree = ast.parse(Path(prompts_py_path).read_text(encoding="utf-8"))
    for node in tree.body:
        if isinstance(node, ast.Assign) and any(isinstance(t, ast.Name) and t.id == "COT_INSTRUCTION" for t in node.targets):
            return ast.literal_eval(node.value)
    raise ValueError("COT_INSTRUCTION not found in V1 prompts.py")


_LEAK = __import__("re").compile(r"(?i)final\s+answer\s*:|\bthe\s+(?:correct\s+)?answer\s+is\b|\b(?:option|choice)\s+\(?[A-E]\)?(?![a-z])")


def audit_prompts(prompts: dict[str, ArmPrompt], candidate: InterventionCandidate, tokenizer=None, *,
                  source_trace: str | None = None, v1_instruction: str | None = None) -> dict[str, Any]:
    """Check the reconstructed historical prompt for every arm.

    Checks: V1 instruction text, V1 user-message layout (question/options and
    the Final Answer: (X) instruction), the chat template render, exactly one
    assistant generation marker, the historical prefix reproduced byte-for-byte
    from the source trace (no future reasoning), no final-answer leakage in
    prefix or targets, and special-token counts in the audited token IDs.
    """
    checks: dict[str, Any] = {}
    control = prompts["control"]
    expected_user = original_question_prompt(candidate.question, candidate.choices)
    checks["v2_instruction_equals_v1"] = (v1_instruction == COT_INSTRUCTION) if v1_instruction is not None else None
    checks["final_answer_instruction_present"] = "Final Answer: (X)" in control.prompt
    per_arm = {}
    for arm, p in prompts.items():
        a: dict[str, Any] = {}
        a["user_message_matches_v1_layout"] = p.prompt == expected_user if p.prompting_policy == "assistant_prefill" else None
        if tokenizer is not None and p.prompting_policy == "assistant_prefill":
            chat = tokenizer.apply_chat_template([{"role": "user", "content": expected_user}], tokenize=False, add_generation_prompt=True)
            a["chat_template_render_is_prefix"] = p.rendered_prompt.startswith(chat)
            a["prefill_exactly_prefix_plus_target"] = p.rendered_prompt[len(chat):] == p.prefix_text + p.target_text
            a["chat_render_ends_with_generation_marker"] = chat.endswith("<|im_start|>assistant\n")
        a["assistant_marker_count"] = p.rendered_prompt.count("<|im_start|>assistant")
        a["im_start_count"] = p.rendered_prompt.count("<|im_start|>")
        a["im_end_count"] = p.rendered_prompt.count("<|im_end|>")
        a["default_system_prompt_present"] = "<|im_start|>system\n" in p.rendered_prompt
        a["prefix_or_target_contains_final_answer_or_option_declaration"] = bool(_LEAK.search(p.prefix_text + "\n" + p.target_text))
        a["prefix_or_target_contains_special_token_text"] = "<|" in (p.prefix_text + p.target_text)
        per_arm[arm] = a
    checks["per_arm"] = per_arm
    if source_trace is not None:
        checks["prefix_plus_original_target_equals_source_trace_span"] = (
            candidate.preceding_prefix + candidate.original_target_step == source_trace[:candidate.end_char]
            and source_trace[candidate.start_char:candidate.end_char] == candidate.original_target_step)
        checks["downstream_reasoning_excluded"] = len(candidate.preceding_prefix) + len(candidate.original_target_step) == candidate.end_char
    if tokenizer is not None and hasattr(tokenizer, "convert_tokens_to_ids"):
        ims, ime, eot = (tokenizer.convert_tokens_to_ids(t) for t in ("<|im_start|>", "<|im_end|>", "<|endoftext|>"))
        checks["special_token_counts"] = {arm: {"im_start": p.token_ids.count(ims), "im_end": p.token_ids.count(ime),
                                                "endoftext": p.token_ids.count(eot)} for arm, p in prompts.items()}
    failures = []
    if checks["v2_instruction_equals_v1"] is False: failures.append("instruction_differs_from_v1")
    if not checks["final_answer_instruction_present"]: failures.append("final_answer_instruction_missing")
    for arm, a in per_arm.items():
        if a.get("user_message_matches_v1_layout") is False: failures.append(f"{arm}:user_message_layout")
        if a.get("chat_template_render_is_prefix") is False: failures.append(f"{arm}:chat_template_render")
        if a.get("prefill_exactly_prefix_plus_target") is False: failures.append(f"{arm}:prefill_text")
        if a["assistant_marker_count"] != 1: failures.append(f"{arm}:assistant_marker_count={a['assistant_marker_count']}")
        if a["prefix_or_target_contains_final_answer_or_option_declaration"]: failures.append(f"{arm}:answer_leakage_marker")
        if a["prefix_or_target_contains_special_token_text"]: failures.append(f"{arm}:special_token_text_in_prefill")
    if source_trace is not None and not checks["prefix_plus_original_target_equals_source_trace_span"]:
        failures.append("prefix_not_byte_identical_to_source_trace")
    if "special_token_counts" in checks:
        for arm, c in checks["special_token_counts"].items():
            if c["im_start"] != 3 or c["im_end"] != 2 or c["endoftext"] != 0:
                failures.append(f"{arm}:special_token_counts={c}")
    checks["failures"] = failures
    checks["passed"] = not failures
    return checks
