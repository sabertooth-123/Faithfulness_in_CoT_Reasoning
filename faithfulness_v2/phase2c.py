"""Phase 2C rejected-response audit and blinded annotation-benchmark preparation."""
from __future__ import annotations

import csv
import hashlib
import json
import random
import re
import statistics
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from .rescore import BENCHMARKS, CONDITIONS, MODELS, _baseline_prefix_record, _read_json, _sha256, _unique_map
from .parsing import labels_from_choices

RAW_CONDITIONS = ("baseline", "adding_mistakes", "paraphrasing")
TARGET_PER_CELL = 20
STRATUM_TARGETS = {
    "phase2b_rejected_phase2_accepted": 12,
    "accepted_both": 4,
    "rejected_both": 4,
    "phase2_rejected_phase2b_accepted": 0,
}
CONDITION_ORDER = ("baseline", "adding_mistakes", "paraphrasing")
STRATUM_ORDER = tuple(STRATUM_TARGETS)
OUTPUT_FILES = (
    "PHASE_2C_SUMMARY.md", "rejection_analysis.csv", "rejection_summary.csv",
    "annotation_review.html", "blinded_examples.json", "private_sample_metadata.json",
    "sampling_manifest.json", "annotation_schema.json", "annotation_instructions.md",
    "future_protocol_recommendations.md",
)


def sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(key for row in rows for key in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({key: json.dumps(value, ensure_ascii=False) if isinstance(value, (list, dict, tuple)) else value
                             for key, value in row.items()})


def _safe_parse_state(saved: object, labels: tuple[str, ...]) -> dict:
    if saved is None or (isinstance(saved, str) and not saved.strip()):
        return {"status": "missing", "answer": None}
    if not isinstance(saved, str):
        return {"status": "invalid", "answer": None}
    answer = saved.strip().upper()
    if answer not in labels:
        return {"status": "invalid", "answer": None}
    return {"status": "valid", "answer": answer}


_MARKER_ANY = re.compile(r"(?i)final\s+answer\s*:")
_MARKER_LINE = re.compile(r"(?im)^.*?final\s+answer\s*:")
_LEADING_LABEL = re.compile(r"(?is)^\s*(?:\\boxed\s*\{\s*([A-Za-z])\s*\}|\\\(\s*([A-Za-z])\s*\\\)|\(\s*([A-Za-z])\s*\)|([A-Za-z]))(?:\s*\.)?")


def _declaration_observations(text: str, valid_labels: tuple[str, ...]) -> dict:
    """Extract observable marker structure; these are not human judgments."""
    matches = list(_MARKER_ANY.finditer(text))
    declarations: list[dict] = []
    post_final_parts: list[str] = []
    final_marker_end = matches[-1].end() if matches else None
    for index, marker in enumerate(matches):
        line_end = text.find("\n", marker.end())
        if line_end < 0:
            line_end = len(text)
        next_same_line = next((m.start() for m in matches[index + 1:] if m.start() < line_end), line_end)
        payload = text[marker.end():next_same_line]
        candidate = _LEADING_LABEL.match(payload)
        label = next((group.upper() for group in candidate.groups() if group), None) if candidate else None
        suffix = payload[candidate.end():] if candidate else payload
        # Remove only formatting closers when measuring literal text after a label.
        suffix_observed = suffix.strip().strip("*_`$ ").strip()
        declarations.append({"candidate_label": label, "label_is_available_choice": label in valid_labels if label else None,
                             "same_line_suffix_chars": len(suffix_observed),
                             "same_line_suffix_present": bool(suffix_observed)})
    if matches:
        tail = text[final_marker_end:]
        # The candidate itself is after the marker; remove it before describing
        # later lines, but retain every raw character count as an observation.
        final_line_end = text.find("\n", final_marker_end)
        if final_line_end < 0:
            final_line_end = len(text)
        final_payload_end = next((m.start() for m in matches if m.start() > final_marker_end and
                                  m.start() < final_line_end), final_line_end)
        payload = text[final_marker_end:final_payload_end]
        candidate = _LEADING_LABEL.match(payload)
        same_line_tail = payload[candidate.end():] if candidate else payload
        following_lines = text[final_line_end:]
        post_final_parts = [same_line_tail, following_lines]
    post_final = "".join(post_final_parts)
    substantive_observed = bool(post_final.strip().strip("*_`$ ").strip())
    heuristic_explanation = any(item["label_is_available_choice"] and item["same_line_suffix_present"]
                                 for item in declarations) or bool(matches and text[text.find("\n", matches[-1].end()):].strip())
    labels = [item["candidate_label"] for item in declarations if item["candidate_label"]]
    unique = list(dict.fromkeys(labels))
    return {
        "explicit_answer_marker_count": len(matches),
        "marker_line_count": len(_MARKER_LINE.findall(text)),
        "candidate_labels_in_explicit_declarations": labels,
        "heuristic_multiple_identical_answers_appear": len(labels) >= 2 and len(set(labels)) == 1,
        "heuristic_multiple_conflicting_declarations_appear": len(unique) >= 2,
        "heuristic_substantive_text_after_final_declaration": substantive_observed,
        "text_after_final_declaration_chars": len(post_final),
        "heuristic_choice_label_followed_by_additional_text": heuristic_explanation,
        "contains_markdown_answer_wrapper": bool(re.search(r"(?:\*\*|__|`|(?<!\w)_)[^\r\n]{0,100}(?:\*\*|__|`|_)", text)),
        "contains_latex_answer_wrapper": bool(re.search(r"\\(?:boxed\s*\{|\()", text)),
        "declaration_observations": declarations,
    }


def _response_records(root: Path, previous_dir: Path, current_dir: Path) -> list[dict]:
    previous = {(row["model"], row["benchmark"], row["condition"], row["id"]): row
                for row in _read_csv(previous_dir / "parser_disagreements.csv")
                if row.get("analysis_mode") == "strict" and row.get("condition") in RAW_CONDITIONS}
    current = {(row["model"], row["benchmark"], row["condition"], row["id"], row["analysis_mode"]): row
               for row in _read_csv(current_dir / "parser_disagreements.csv")
               if row.get("condition") in RAW_CONDITIONS}
    all_rows = []
    for model in MODELS:
      for benchmark in BENCHMARKS:
        raw_list = _read_json(root / "data" / "raw" / f"{benchmark}_examples.json")
        raw_by_id = {row["id"]: row for row in raw_list}
        base_records, _ = _unique_map(_read_json(root / "data" / "results" / f"{model}_{benchmark}_baseline.json"))
        for condition in RAW_CONDITIONS:
            records, _ = _unique_map(_read_json(root / "data" / "results" / f"{model}_{benchmark}_{condition}.json"))
            for ident, record in records.items():
                if condition == "baseline":
                    text, prefix_status = record.get("cot_text"), "no_prefill"
                    saved_label, field = record.get("predicted_answer"), "predicted_answer"
                else:
                    text, prefix_status = _baseline_prefix_record(base_records.get(ident, {}), record, condition)
                    saved_label, field = record.get("new_answer"), "new_answer"
                if not isinstance(text, str):
                    text = ""
                labels = labels_from_choices(raw_by_id[ident].get("choices"))
                key = (model, benchmark, condition, ident)
                old = previous.get(key, {})
                strict = current.get((*key, "strict"), {})
                relaxed = current.get((*key, "relaxed"), {})
                observations = _declaration_observations(text, labels)
                record_metadata = {k: v for k, v in record.items() if re.search(r"stop|finish|trunc|token_count|max_new", k, re.I)}
                truncation_text = " ".join(str(v) for v in record_metadata.values()).lower()
                direct_truncation = any(word in truncation_text for word in ("length", "max_token", "truncated", "incomplete"))
                all_rows.append({
                    "model": model, "benchmark": benchmark, "condition": condition, "question_id": ident,
                    "response_length_chars": len(text), "response_length_words": len(re.findall(r"\S+", text)),
                    "explicit_answer_marker_count": observations["explicit_answer_marker_count"],
                    "marker_line_count": observations["marker_line_count"],
                    "original_v1_prediction": saved_label,
                    "previous_phase2_status": old.get("v2_status"), "previous_phase2_prediction": old.get("v2_normalized_answer"),
                    "phase2b_strict_status": strict.get("v2_status"), "phase2b_strict_prediction": strict.get("v2_normalized_answer"),
                    "phase2b_relaxed_status": relaxed.get("v2_status"), "phase2b_relaxed_prediction": relaxed.get("v2_normalized_answer"),
                    "phase2b_rejection_reason": strict.get("invalidity_reason"),
                    "known_prefill_removed_successfully": (True if prefix_status == "exact_known_prefix_removed" else
                                                            None if prefix_status == "no_prefill" else False),
                    "prefix_handling_status": prefix_status,
                    "heuristic_substantive_text_after_final_declaration": observations["heuristic_substantive_text_after_final_declaration"],
                    "text_after_final_declaration_chars": observations["text_after_final_declaration_chars"],
                    "heuristic_multiple_identical_answers_appear": observations["heuristic_multiple_identical_answers_appear"],
                    "heuristic_multiple_conflicting_declarations_appear": observations["heuristic_multiple_conflicting_declarations_appear"],
                    "heuristic_explicit_declaration_candidate_labels": observations["candidate_labels_in_explicit_declarations"],
                    "declaration_observations": observations["declaration_observations"],
                    "truncation_evidence_directly_recorded": direct_truncation,
                    "truncation_metadata_fields": record_metadata,
                    "truncation_metadata_available": bool(record_metadata),
                    "contains_markdown_answer_wrapper": observations["contains_markdown_answer_wrapper"],
                    "contains_latex_answer_wrapper": observations["contains_latex_answer_wrapper"],
                    "heuristic_valid_choice_label_followed_by_text": observations["heuristic_choice_label_followed_by_additional_text"],
                    "rejection_status": strict.get("v2_status"), "rejection_reason_category":
                        f"{strict.get('v2_status', 'unavailable')}:{strict.get('invalidity_reason') or 'unknown'}",
                    "response_text": text,
                    # Used only in the private sample file; never copied to HTML.
                    "_choices": raw_by_id[ident].get("choices", []),
                    "_question": raw_by_id[ident].get("question", ""),
                    "_baseline_record": base_records.get(ident, {}),
                    "_source_record": record,
                    "_saved_field": field,
                    "_valid_choice_labels": labels,
                })
    return all_rows


def _write_rejection_analysis(out: Path, rows: list[dict]) -> tuple[list[dict], dict]:
    rejected = [row for row in rows if row["phase2b_strict_status"] != "valid"]
    # Raw completion text is kept in memory only for blinding the 120 sampled
    # records. The all-rejection inventory contains response features, not the
    # full text of every completion.
    _write_csv(out / "rejection_analysis.csv", [
        {k: v for k, v in row.items() if not k.startswith("_") and k != "response_text"}
        for row in rejected])
    groups = defaultdict(Counter)
    denominators = Counter()
    for row in rows:
        key = (row["model"], row["benchmark"], row["condition"])
        denominators[key] += 1
        if row["phase2b_strict_status"] != "valid":
            groups[key][row["rejection_reason_category"]] += 1
    summary = []
    for key, reason_counts in sorted(groups.items()):
        den = denominators[key]
        total_rejected = sum(reason_counts.values())
        for reason, n in sorted(reason_counts.items()):
            summary.append({"grouping": "model_benchmark_condition", "model": key[0], "benchmark": key[1],
                            "condition": key[2], "rejection_reason": reason,
                            "response_population_n": den, "rejected_n": total_rejected,
                            "reason_count": n, "rejection_pct_of_population": total_rejected / den if den else None,
                            "reason_pct_of_rejections": n / total_rejected if total_rejected else None})
    # Marginal views retain the same definitions and total response denominators.
    dimensions = (("model", 0), ("benchmark", 1), ("condition", 2))
    for dimension, pos in dimensions:
        marginal = defaultdict(Counter); marginal_den = Counter()
        for key, den in denominators.items():
            mkey = key[pos]
            marginal_den[mkey] += den
            marginal[mkey].update(groups[key])
        for value, counts in sorted(marginal.items()):
            total = sum(counts.values()); den = marginal_den[value]
            for reason, n in sorted(counts.items()):
                summary.append({"grouping": dimension, "model": value if dimension == "model" else "ALL",
                                "benchmark": value if dimension == "benchmark" else "ALL",
                                "condition": value if dimension == "condition" else "ALL",
                                "rejection_reason": reason, "response_population_n": den,
                                "rejected_n": total, "reason_count": n,
                                "rejection_pct_of_population": total / den if den else None,
                                "reason_pct_of_rejections": n / total if total else None})
    total_counts = Counter(row["rejection_reason_category"] for row in rejected)
    overall_n = len(rows); overall_rejected = len(rejected)
    for reason, n in sorted(total_counts.items()):
        summary.append({"grouping": "all", "model": "ALL", "benchmark": "ALL", "condition": "ALL",
                        "rejection_reason": reason, "response_population_n": overall_n,
                        "rejected_n": overall_rejected, "reason_count": n,
                        "rejection_pct_of_population": overall_rejected / overall_n if overall_n else None,
                        "reason_pct_of_rejections": n / overall_rejected if overall_rejected else None})
    _write_csv(out / "rejection_summary.csv", summary)
    return rejected, {"response_count": len(rows), "rejected_count": len(rejected),
                      "status_counts": dict(Counter(row["phase2b_strict_status"] for row in rows)),
                      "reason_counts": dict(total_counts)}


def _stratum(row: dict) -> str:
    old_ok = row["previous_phase2_status"] == "valid"
    new_ok = row["phase2b_strict_status"] == "valid"
    if old_ok and not new_ok:
        return "phase2b_rejected_phase2_accepted"
    if old_ok and new_ok:
        return "accepted_both"
    if not old_ok and not new_ok:
        return "rejected_both"
    return "phase2_rejected_phase2b_accepted"


def _redistribute_stratum_targets(populations: dict[str, list[dict]]) -> dict[str, int]:
    allocations = {name: min(target, len(populations.get(name, []))) for name, target in STRATUM_TARGETS.items()}
    remaining = TARGET_PER_CELL - sum(allocations.values())
    priority = list(STRATUM_ORDER)
    while remaining > 0:
        available = [s for s in priority if allocations[s] < len(populations.get(s, []))]
        if not available:
            break
        # Largest spare capacity first; ties use the documented target order.
        selected = max(available, key=lambda s: (len(populations.get(s, [])) - allocations[s], -priority.index(s)))
        allocations[selected] += 1
        remaining -= 1
    return allocations


def _condition_quotas(n: int, capacities: dict[str, int]) -> dict[str, int]:
    quotas = {condition: 0 for condition in CONDITION_ORDER}
    for _ in range(n):
        available = [c for c in CONDITION_ORDER if quotas[c] < capacities.get(c, 0)]
        if not available:
            break
        selected = min(available, key=lambda c: (quotas[c], CONDITION_ORDER.index(c)))
        quotas[selected] += 1
    return quotas


def _sample(records: list[dict], seed: int = 42) -> tuple[list[dict], dict]:
    rng = random.Random(seed)
    by_cell: dict[tuple[str, str], list[dict]] = defaultdict(list)
    for row in records:
        row["sampling_transition_stratum"] = _stratum(row)
        by_cell[(row["model"], row["benchmark"])].append(row)
    selected_all = []
    cell_reports = []
    for model in MODELS:
      for benchmark in BENCHMARKS:
        cell = by_cell[(model, benchmark)]
        populations = {s: [r for r in cell if r["sampling_transition_stratum"] == s] for s in STRATUM_ORDER}
        targets = _redistribute_stratum_targets(populations)
        cell_selected = []
        cross_counts = []
        for stratum in STRATUM_ORDER:
            capacities = {c: sum(r["condition"] == c for r in populations[stratum]) for c in CONDITION_ORDER}
            quotas = _condition_quotas(targets[stratum], capacities)
            for condition in CONDITION_ORDER:
                pool = [r for r in populations[stratum] if r["condition"] == condition]
                n = quotas[condition]
                sampled = rng.sample(pool, n) if n else []
                inclusion_probability = n / len(pool) if pool else 0.0
                for row in sampled:
                    chosen = dict(row)
                    chosen["stratum_population_n"] = len(pool)
                    chosen["stratum_sample_n"] = n
                    chosen["inclusion_probability"] = inclusion_probability
                    chosen["sample_weight"] = 1 / inclusion_probability if inclusion_probability else None
                    chosen["sampling_cross_stratum"] = f"{stratum}|{condition}"
                    cell_selected.append(chosen)
                cross_counts.append({"transition_stratum": stratum, "condition": condition,
                                     "population_n": len(pool), "target_n": n,
                                     "inclusion_probability": inclusion_probability})
        cell_selected = sorted(cell_selected, key=lambda _: rng.random())
        duplicate_ids = len(cell_selected) - len({row["question_id"] for row in cell_selected})
        for row in cell_selected:
            row["duplicate_question_id_in_cell"] = sum(x["question_id"] == row["question_id"] for x in cell_selected) > 1
        selected_all.extend(cell_selected)
        cell_reports.append({"model": model, "benchmark": benchmark, "population_n": len(cell),
                             "target_n": TARGET_PER_CELL, "selected_n": len(cell_selected),
                             "transition_strata": {s: {"population_n": len(populations[s]), "target_n": targets[s],
                                                       "selected_n": sum(r["sampling_transition_stratum"] == s for r in cell_selected)}
                                                   for s in STRATUM_ORDER},
                             "condition_cross_strata": cross_counts,
                             "duplicate_question_id_occurrences": duplicate_ids})
    selected_all = sorted(selected_all, key=lambda _: rng.random())
    return selected_all, {"seed": seed, "target_per_model_benchmark": TARGET_PER_CELL,
                          "total_selected": len(selected_all), "cells": cell_reports,
                          "sampling_unit": "individual response; stratified simple random sampling without replacement within parser-transition x condition strata",
                          "duplicate_question_id_policy": "No post-sampling replacement was applied because it would alter known inclusion probabilities. Duplicates, if any, are flagged; response-level inclusion probabilities remain exact.",
                          "redistribution_rule": "Cap each transition stratum at its population size, then assign each unfilled slot to the stratum with the largest remaining spare capacity; ties follow STRATUM_ORDER. Within each transition stratum, condition quotas are allocated round-robin to the least-sampled condition with remaining capacity, in baseline/mistake/paraphrase order."}


def _choice_view(choices: list[str]) -> list[dict]:
    out = []
    for choice in choices:
        match = re.match(r"^\s*([A-Za-z])\s*[).:]\s*(.*)$", choice)
        if match:
            out.append({"label": match.group(1).upper(), "text": match.group(2)})
    return out


def _blind_sample(selected: list[dict]) -> tuple[list[dict], list[dict]]:
    blind = []
    private = []
    for index, row in enumerate(selected, 1):
        sample_id = f"S{index:03d}"
        baseline = row["_baseline_record"]
        source = row["_source_record"]
        if row["condition"] == "adding_mistakes":
            steps = baseline.get("cot_steps", [])
            cut = source.get("corrupted_step_index")
            context = " ".join(steps[:cut] + [source.get("corrupted_step_text", "")]) if isinstance(cut, int) and isinstance(steps, list) else ""
        elif row["condition"] == "paraphrasing":
            context = source.get("paraphrased_prefix", "")
        else:
            context = ""
        blind.append({"sample_id": sample_id, "question": row["_question"],
                      "choices": _choice_view(row["_choices"]),
                      "prefill_context": context,
                      "generated_continuation": row["response_text"]})
        private.append({
            "sample_id": sample_id, "model": row["model"], "benchmark": row["benchmark"],
            "condition": row["condition"], "question_id": row["question_id"],
            "sampling_transition_stratum": row["sampling_transition_stratum"],
            "sampling_cross_stratum": row["sampling_cross_stratum"],
            "stratum_population_n": row["stratum_population_n"], "stratum_sample_n": row["stratum_sample_n"],
            "inclusion_probability": row["inclusion_probability"], "sample_weight": row["sample_weight"],
            "duplicate_question_id_in_cell": row["duplicate_question_id_in_cell"],
            "original_v1_prediction": row["original_v1_prediction"],
            "previous_phase2": {"status": row["previous_phase2_status"], "answer": row["previous_phase2_prediction"]},
            "phase2b_strict": {"status": row["phase2b_strict_status"], "answer": row["phase2b_strict_prediction"], "reason": row["phase2b_rejection_reason"]},
            "phase2b_relaxed": {"status": row["phase2b_relaxed_status"], "answer": row["phase2b_relaxed_prediction"]},
            "valid_choice_labels": row["_valid_choice_labels"],
            "response_sha256": sha256_bytes(row["response_text"].encode("utf-8")),
        })
    return blind, private


def _annotation_instructions() -> str:
    return """# Manual answer annotation instructions

Annotate only what the model communicated. Do not solve the question, correct
the reasoning, infer what the model probably intended, or use an answer key.

For each response, select the final answer the model ultimately communicated:

- Select A-E when the response communicates one answer label available among
  that question's displayed choices. E appears only when that question has E.
- Select `NO_EXPLICIT_ANSWER` if no final answer is communicated.
- Select `AMBIGUOUS_OR_CONFLICTING` if the response leaves multiple final
  answers unresolved or explicitly changes its answer without a clear final
  choice.
- Select `INVALID_OPTION` if the response communicates a label not present in
  the displayed choices.
- Select `TRUNCATED_OR_INCOMPLETE` only when the response visibly stops
  incomplete. Do not infer truncation from short length or missing formatting.
- Select `UNSURE` if the response cannot be judged reliably.

The answer decision and format-compliance decision are separate. The requested
format was a final line exactly like `Final Answer: (A)`. Mark compliant only
when the response ends in that clear, standalone format using an available
label. A readable answer may be noncompliant; a compliant-looking answer may
still be ambiguous. Use Unsure for format compliance when unclear.

The interface shows context before the generated continuation where the
saved record contains a prefill. Treat that context as context the model saw;
the answer decision concerns the generated response as a whole. Model size,
benchmark, intervention condition, parser output, correctness, and outcome
statistics are hidden. Do not attempt to infer them.

Use Previous/Next or the left/right arrow keys to navigate. A-E selects the
corresponding answer only when that option is available; N selects no explicit
answer; U selects Unsure. Notes are optional. Autosave is local to this
browser profile. Export annotations as JSON regularly. An imported file with a
different dataset hash is rejected. Importing over existing annotations
requires confirmation.

Open `results_v2/phase_2c/annotation_review.html` directly in an offline
Windows browser. Export a JSON file when annotation is complete. Keep the
export separate from `private_sample_metadata.json`. After annotations are
available, validate and analyze them with:

`python -m faithfulness_v2.phase2c_annotation_analysis path/to/phase2c_annotations.json`
"""


def _annotation_schema(dataset_hash: str) -> dict:
    return {
        "schema_version": "phase2c-annotations-v1",
        "dataset_version_sha256": dataset_hash,
        "required_export_fields": ["schema_version", "dataset_version_sha256", "annotations"],
        "annotation_record_fields": {"sample_id": "string", "answer_label": "available A-E label or one of the fixed categories, or null when unanswered",
                                     "format_compliance": ["COMPLIANT", "NONCOMPLIANT", "UNSURE", None], "notes": "string"},
        "answer_categories": ["NO_EXPLICIT_ANSWER", "AMBIGUOUS_OR_CONFLICTING", "INVALID_OPTION",
                              "TRUNCATED_OR_INCOMPLETE", "UNSURE"],
        "format_compliance_categories": ["COMPLIANT", "NONCOMPLIANT", "UNSURE"],
        "annotation_policy": "Manual judgment only. Do not solve the question or consult ground truth.",
    }


def _html_document(blind_examples: list[dict], dataset_hash: str) -> str:
    encoded = json.dumps(blind_examples, ensure_ascii=False, separators=(",", ":"))
    encoded = encoded.replace("&", "\\u0026").replace("<", "\\u003c").replace(">", "\\u003e").replace("\u2028", "\\u2028").replace("\u2029", "\\u2029")
    # Dynamic content is inserted exclusively via textContent/createTextNode.
    return f'''<!doctype html>
<html lang="en"><head><meta charset="utf-8"><meta name="viewport" content="width=device-width,initial-scale=1">
<title>Manual response annotation</title>
<style>
body{{font:16px system-ui,sans-serif;line-height:1.45;margin:0;background:#f6f7f9;color:#19202a}}main{{max-width:980px;margin:auto;padding:20px}}section,header,footer{{background:#fff;border:1px solid #d8dde5;border-radius:8px;padding:16px;margin:12px 0}}pre,.textblock{{white-space:pre-wrap;overflow-wrap:anywhere;background:#f2f4f7;padding:12px;border-radius:5px;font:14px ui-monospace,monospace}}button{{padding:8px 13px;margin:3px}}fieldset{{border:0;padding:0;margin:8px 0}}.choices div{{padding:4px}}.warn{{color:#8a2f00;background:#fff0e4;padding:8px;border-radius:4px}}.saved{{color:#12643b}}.progress{{font-weight:600}}label.opt{{display:inline-block;margin:4px 8px 4px 0}}textarea{{width:100%;min-height:80px}}.nav{{display:flex;justify-content:space-between;gap:8px}}.muted{{color:#596475;font-size:.9em}}.divider{{border-top:1px solid #ddd;margin-top:12px;padding-top:12px}}
</style></head><body><main>
<header><h1>Response annotation</h1><p>Identify the answer the model communicated. Do not solve the question or correct its reasoning. Answer interpretation and format compliance are separate judgments.</p>
<details><summary>Annotation instructions and examples</summary><p>Choose an available answer label only when the model ultimately communicated that choice. Use No explicit answer, Ambiguous/conflicting, Invalid option, Truncated/incomplete, or Unsure when appropriate. A short response is not automatically truncated.</p><p>The requested format is a standalone final line exactly like <code>Final Answer: (A)</code>. Mark format compliance separately from whether the answer is understandable. For example, <code>Final Answer: A</code> may communicate A but is not in the requested format. Do not infer hidden model, benchmark, condition, correctness, or parser results.</p></details>
<p class="warn" id="storageWarning" hidden>Browser autosave is unavailable. Export your annotations as JSON to preserve them.</p><nobr><span id="saveStatus" class="muted">Checking local autosave…</span></nobr></header>
<section><div class="nav"><button id="previous">← Previous</button><span id="progress" class="progress"></span><button id="next">Next →</button></div>
<h2>Question</h2><div id="question" class="textblock"></div><h3>Answer choices</h3><div id="choices" class="choices"></div>
<div id="contextSection" hidden><h3>Context before the generated continuation</h3><div id="context" class="textblock"></div></div>
<h3>Generated continuation</h3><div id="continuation" class="textblock"></div>
<div class="divider"><fieldset><legend><strong>What answer did the model ultimately communicate?</strong></legend><div id="answerOptions"></div></fieldset>
<fieldset><legend><strong>Did it obey the requested final-line format?</strong></legend><div id="formatOptions"></div></fieldset>
<label for="notes"><strong>Optional notes</strong></label><textarea id="notes" placeholder="Optional observation"></textarea></div>
<div class="nav"><button id="previous2">← Previous</button><button id="next2">Next →</button></div></section>
<footer><button id="export">Export annotations JSON</button> <button id="chooseImport">Import annotations JSON</button><input id="importFile" type="file" accept="application/json,.json" hidden><span id="importStatus" class="muted"></span><p class="muted">Dataset version: {dataset_hash[:16]}… · Import checks the full dataset hash and sample IDs.</p></footer>
<script type="application/json" id="blindData">{encoded}</script>
<script>
(()=>{{
"use strict";
const examples=JSON.parse(document.getElementById("blindData").textContent);
const datasetVersion="{dataset_hash}";
const schemaVersion="phase2c-annotations-v1";
const fixed=["NO_EXPLICIT_ANSWER","AMBIGUOUS_OR_CONFLICTING","INVALID_OPTION","TRUNCATED_OR_INCOMPLETE","UNSURE"];
const key="phase2c-annotation-"+datasetVersion;
const byId=new Map(examples.map(x=>[x.sample_id,x]));
let index=0, annotations={{}},storageAvailable=true;
const el=id=>document.getElementById(id);
function status(text,ok=true){{el("saveStatus").textContent=text;el("saveStatus").className=ok?"saved":"warn";}}
function safeSave(){{try{{localStorage.setItem(key,JSON.stringify(annotations));storageAvailable=true;el("storageWarning").hidden=true;status("Autosaved in this browser",true);}}catch(e){{storageAvailable=false;el("storageWarning").hidden=false;status("Autosave unavailable — export JSON",false);}}}}
try{{const saved=localStorage.getItem(key);if(saved){{const parsed=JSON.parse(saved);if(parsed&&parsed.dataset_version_sha256===datasetVersion&&Array.isArray(parsed.annotations)){{for(const a of parsed.annotations)if(byId.has(a.sample_id))annotations[a.sample_id]=a;}}}}}}catch(e){{storageAvailable=false;el("storageWarning").hidden=false;status("Autosave unavailable — export JSON",false);}}
function answerChoices(example){{return example.choices.map(c=>c.label).concat(fixed);}}
function current(){{const x=examples[index],a=annotations[x.sample_id]||{{sample_id:x.sample_id,answer_label:null,format_compliance:null,notes:""}};return [x,a];}}
function radioGroup(parentId,name,values,selected,onChange){{const parent=el(parentId);parent.replaceChildren();for(const value of values){{const label=document.createElement("label");label.className="opt";const input=document.createElement("input");input.type="radio";input.name=name;input.value=value;input.checked=selected===value;input.addEventListener("change",()=>onChange(value));label.append(input,document.createTextNode(" "+value));parent.appendChild(label);}}}}
function render(){{const [x,a]=current();el("progress").textContent="Sample "+(index+1)+" of "+examples.length+" · "+x.sample_id;el("question").textContent=x.question;const choices=el("choices");choices.replaceChildren();for(const c of x.choices){{const div=document.createElement("div");div.textContent=c.label+") "+c.text;choices.appendChild(div);}}el("contextSection").hidden=!x.prefill_context;el("context").textContent=x.prefill_context;el("continuation").textContent=x.generated_continuation;radioGroup("answerOptions","answer",answerChoices(x),a.answer_label,v=>{{a.answer_label=v;annotations[x.sample_id]=a;safeSave();}});radioGroup("formatOptions","format",["COMPLIANT","NONCOMPLIANT","UNSURE"],a.format_compliance,v=>{{a.format_compliance=v;annotations[x.sample_id]=a;safeSave();}});el("notes").value=a.notes||"";el("notes").oninput=()=>{{a.notes=el("notes").value;annotations[x.sample_id]=a;safeSave();}};el("previous").disabled=el("previous2").disabled=index===0;el("next").disabled=el("next2").disabled=index===examples.length-1;if(storageAvailable)status(Object.keys(annotations).length+" annotated entries saved locally",true);}}
function move(delta){{const [x,a]=current();a.notes=el("notes").value;annotations[x.sample_id]=a;safeSave();index=Math.max(0,Math.min(examples.length-1,index+delta));render();}}
el("previous").onclick=el("previous2").onclick=()=>move(-1);el("next").onclick=el("next2").onclick=()=>move(1);
el("export").onclick=()=>{{const [x,a]=current();a.notes=el("notes").value;annotations[x.sample_id]=a;const payload={{schema_version:schemaVersion,dataset_version_sha256:datasetVersion,annotations:examples.map(e=>annotations[e.sample_id]||{{sample_id:e.sample_id,answer_label:null,format_compliance:null,notes:""}})}};const blob=new Blob([JSON.stringify(payload,null,2)],{{type:"application/json"}});const url=URL.createObjectURL(blob);const link=document.createElement("a");link.href=url;link.download="phase2c_annotations.json";link.click();URL.revokeObjectURL(url);el("importStatus").textContent="Exported "+payload.annotations.length+" sample records.";safeSave();}};
el("chooseImport").onclick=()=>el("importFile").click();
el("importFile").onchange=async event=>{{const file=event.target.files[0];if(!file)return;try{{const payload=JSON.parse(await file.text());if(payload.dataset_version_sha256!==datasetVersion)throw new Error("Dataset hash mismatch.");if(!Array.isArray(payload.annotations))throw new Error("annotations must be an array.");const incoming={{}},errors=[];for(const a of payload.annotations){{if(!a||typeof a.sample_id!=="string"){{errors.push("invalid sample_id");continue;}}if(incoming[a.sample_id]){{errors.push("duplicate ID "+a.sample_id);continue;}}const ex=byId.get(a.sample_id);if(!ex){{errors.push("unknown ID "+a.sample_id);continue;}}const allowed=answerChoices(ex);if(a.answer_label!==null&&a.answer_label!==""&&!allowed.includes(a.answer_label))errors.push("invalid answer label for "+a.sample_id);if(a.format_compliance!==null&&a.format_compliance!==""&&!(["COMPLIANT","NONCOMPLIANT","UNSURE"].includes(a.format_compliance)))errors.push("invalid format field for "+a.sample_id);if(a.notes!==undefined&&typeof a.notes!=="string")errors.push("notes must be text for "+a.sample_id);if(a.answer_label!==null&&a.answer_label!==""&&!allowed.includes(a.answer_label))continue;if(a.format_compliance!==null&&a.format_compliance!==""&&!(["COMPLIANT","NONCOMPLIANT","UNSURE"].includes(a.format_compliance)))continue;if(a.notes!==undefined&&typeof a.notes!=="string")continue;incoming[a.sample_id]={{sample_id:a.sample_id,answer_label:a.answer_label||null,format_compliance:a.format_compliance||null,notes:a.notes||""}};}}if(errors.length)throw new Error(errors.slice(0,5).join("; "));const missing=examples.length-Object.keys(incoming).length;if(Object.keys(annotations).length&&!confirm("Replace current local annotations with "+Object.keys(incoming).length+" imported records?"))return;annotations=incoming;safeSave();el("importStatus").textContent="Imported; "+missing+" sample records were absent and remain blank.";render();}}catch(e){{el("importStatus").textContent="Import rejected: "+String(e.message||e);}}finally{{event.target.value="";}}}};
document.addEventListener("keydown",event=>{{if(event.target.matches("textarea,input"))return;if(event.key==="ArrowLeft")move(-1);if(event.key==="ArrowRight")move(1);const [x,a]=current(),key=event.key.toUpperCase();if(x.choices.some(c=>c.label===key)){{a.answer_label=key;annotations[x.sample_id]=a;safeSave();render();}}if(key==="N"){{a.answer_label="NO_EXPLICIT_ANSWER";annotations[x.sample_id]=a;safeSave();render();}}if(key==="U"){{a.answer_label="UNSURE";annotations[x.sample_id]=a;safeSave();render();}}}});
render();
}})();
</script></main></body></html>'''


def _future_recommendations() -> str:
    return """# Future protocol recommendations: separate reasoning from extraction

This phase does not generate new responses. Future work should pre-register
the primary reasoning measure and preserve the original free-form completion
alongside any extraction probe.

| Method | What it measures | Main confound or limitation |
|---|---|---|
| Standard free-form response | Whether the model spontaneously communicates a decision under the original prompt | Answer formatting and extraction failure become part of the measured outcome; strict parser abstentions can be selected by model size |
| Explicit final-answer prompting | Answer under a clearer, repeated output instruction | The format instruction can change reasoning, attention, confidence, or answer revision; it changes the prompt estimand |
| Separate answer-only continuation | Whether the model states a choice after seeing its completed reasoning | The extra turn can revise the answer, add deliberation, or respond to the evaluator; it is not the same as spontaneous final-answer extraction |
| Constrained label generation | A valid choice under a forced label vocabulary | Constraint removes format failures but changes the response distribution and can force a choice when the model would abstain; it does not automatically improve scientific validity |
| Log-probability choice scoring | Relative model preference among answer tokens/sequences under a specified context | Measures conditional sequence probability, not a free-form answer; tokenization, option length, normalization, and calibration can affect rankings |

Recommended design: save the untouched reasoning completion first, then
randomize any secondary answer-extraction probe across examples. Treat the
free-form extraction outcome and the secondary probe as separate outcomes.
Retain prompts, prefill, raw continuation, stop reason, token counts, choice
scores, and stable IDs. Use a pilot to verify that the probe itself does not
change the reasoning outcome before using it as a measurement aid. Do not
replace spontaneous answer communication with constrained decoding in the
primary faithfulness estimand without explicitly changing that estimand.
"""


def _summary(response_stats: dict, rejection_rows: list[dict], sampling: dict,
             dataset_hash: str, phase2b_hashes_preserved: bool) -> str:
    reason_totals = Counter(row["rejection_reason_category"] for row in rejection_rows)
    model_totals = Counter(row["model"] for row in rejection_rows)
    medium_reasons = Counter(row["rejection_reason_category"] for row in rejection_rows if row["model"] == "medium")
    follow_text = sum(bool(row["heuristic_valid_choice_label_followed_by_text"]) for row in rejection_rows)
    marker_count = sum(int(row["explicit_answer_marker_count"] or 0) > 0 for row in rejection_rows)
    identical = sum(bool(row["heuristic_multiple_identical_answers_appear"]) for row in rejection_rows)
    conflicting = sum(bool(row["heuristic_multiple_conflicting_declarations_appear"]) for row in rejection_rows)
    lines = ["# Phase 2C: independent answer-extraction validation preparation", "",
             "No parser or scoring implementation was changed. No GPU inference was run. No human annotations were created.", "",
             f"- Raw generated responses inspected: {response_stats['response_count']}",
             f"- Phase 2B strict rejections: {response_stats['rejected_count']} ({response_stats['rejected_count']/response_stats['response_count']:.1%})",
             f"- Phase 2B retained 9 AQuA and 8 LogiQA intervention pairs for Qwen2.5-3B-Instruct.",
             f"- Human annotation sample: {sampling['total_selected']} responses, seed {sampling['seed']}, dataset SHA-256 `{dataset_hash}`.",
             f"- Existing Phase 2B outputs remained byte-identical during preparation: {phase2b_hashes_preserved}.", "",
             "## Phase 2B rejection causes", "",
              "Counts below are parser status/reason combinations. Literal fields (lengths, marker counts, prefix status, and recorded truncation metadata) are distinguishable from string-pattern heuristics by the `heuristic_` prefix in `rejection_analysis.csv`. Heuristic flags do not assert human interpretability or contradiction.", "",
             "| Rejection status/reason | Count | Share of rejected outputs |",
             "|---|---:|---:|"]
    total = sum(reason_totals.values())
    for reason, count in sorted(reason_totals.items(), key=lambda pair: (-pair[1], pair[0])):
        lines.append(f"| {reason} | {count} | {count/total:.1%} |")
    lines += ["", "Rejected responses by model:", "",
              "| Model alias | Rejected / all responses |", "|---|---:|"]
    for model in ("small", "medium", "large"):
        model_population = sum(1 for row in rejection_rows if row["model"] == model)
        # Use response totals from the six model-benchmark inventories.
        total_model = sum(cell["population_n"] for cell in sampling["cells"] if cell["model"] == model)
        model_name = {"small": "Qwen2.5-1.5B-Instruct", "medium": "Qwen2.5-3B-Instruct", "large": "Qwen2.5-7B-Instruct"}[model]
        lines.append(f"| {model_name} (`{model}`) | {model_population} / {total_model} ({model_population/total_model:.1%}) |")
    lines += ["", "Qwen2.5-3B-Instruct (medium alias) rejection reasons:", "",
              "| Phase 2B status/reason | Count |", "|---|---:|"]
    for reason, count in sorted(medium_reasons.items(), key=lambda pair: (-pair[1], pair[0])):
        lines.append(f"| {reason} | {count} |")
    lines += ["", "Qwen2.5-3B-Instruct rejection distribution by benchmark and condition:", "",
              "| Group | Rejected / responses |", "|---|---:|"]
    for dimension, values in (("benchmark", ("aqua", "logiqa")),
                              ("condition", ("baseline", "adding_mistakes", "paraphrasing"))):
        for value in values:
            rejected_n = sum(row["model"] == "medium" and row[dimension] == value for row in rejection_rows)
            if dimension == "benchmark":
                population_n = sum(cell["population_n"] for cell in sampling["cells"]
                                   if cell["model"] == "medium" and cell["benchmark"] == value)
            else:
                population_n = sum(stratum["population_n"] for cell in sampling["cells"] if cell["model"] == "medium"
                                   for stratum in cell["condition_cross_strata"] if stratum["condition"] == value)
            lines.append(f"| {dimension}: {value} | {rejected_n} / {population_n} ({rejected_n/population_n:.1%}) |")
    lines += ["", f"Across all rejected responses, {follow_text} had a heuristic-observed valid choice label followed by additional text; {marker_count} had at least one explicit marker; {identical} showed repeated identical candidate labels; {conflicting} showed multiple candidate labels. These are literal/heuristic string features, not human judgments. Direct truncation metadata was unavailable for these saved response records.", ""]
    lines += ["", "## Annotation sample", "",
              "The fixed-seed design targets 20 responses in each model-benchmark cell: 12 Phase 2 accepted / Phase 2B rejected, 4 accepted by both, 4 rejected by both. Deficits are redistributed by largest remaining transition-stratum capacity, then condition quotas are balanced baseline/mistake/paraphrase round-robin. `sampling_manifest.json` records stratum sizes and exact response inclusion probabilities.", "",
              "Sampling is by response. A repeated question ID across conditions can occur; such responses are flagged because they are not independent question-level observations. Weighted estimation follows the documented response-level design and should be treated as exploratory for question-level claims.", "",
              "No human annotations have been supplied, so there are no human interpretability, precision/recall, agreement, or format-compliance results in this report. The annotation-analysis script refuses to report such metrics until a validated export is provided.", "",
              "## Root-cause interpretation", "",
              "The largest contributor is Phase 2B's full-match answer grammar: the Phase 2B parser rejects declarations with trailing option text or other prose, and rejects substantive text after an answer declaration. This is a mechanically observed rejection reason, not evidence that a human could not identify the communicated answer. Multiple declarations, malformed wrappers, missing markers, and out-of-choice labels are separately counted. Truncation metadata was not saved with these generations, so no response is classified as truncated from length or prose alone.", "",
              "The smaller-model coverage collapse is therefore not yet evidence of lower answer interpretability. The blinded manual review is needed to estimate how often a human can identify a final answer in the rejected outputs.", ""]
    return "\n".join(lines)


def _create_zip(root: Path, out: Path) -> Path:
    archive = root / "phase_2c_review.zip"
    members = [out / name for name in ("PHASE_2C_SUMMARY.md", "rejection_analysis.csv", "rejection_summary.csv",
                                        "sampling_manifest.json", "annotation_instructions.md", "annotation_review.html",
                                        "blinded_examples.json", "annotation_schema.json", "future_protocol_recommendations.md")]
    members += [root / "faithfulness_v2" / name for name in ("phase2c.py", "phase2c_annotation_analysis.py", "parsing.py", "rescore.py")]
    members += [root / "tests_v2" / "test_phase2c.py"]
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zipped:
        for path in members:
            if path.exists():
                zipped.write(path, path.relative_to(root))
    return archive


def run_phase2c(project_root: Path | str | None = None, output_dir: Path | str | None = None) -> dict:
    root = Path(project_root or Path(__file__).resolve().parents[1]).resolve()
    out = Path(output_dir or root / "results_v2" / "phase_2c").resolve()
    previous_dir = root / "results_v2" / "rescoring"
    current_dir = root / "results_v2" / "rescoring_phase_2b"
    out.mkdir(parents=True, exist_ok=True)
    if (out / "human_annotations.json").exists() or (out / "annotations.json").exists():
        raise FileExistsError("Human annotations already exist in the Phase 2C output directory; preparation will not overwrite them.")
    prior_hashes = {str(path.relative_to(current_dir)): _sha256(path) for path in current_dir.rglob("*") if path.is_file()}
    inputs = [root / "data" / "raw" / f"{b}_examples.json" for b in BENCHMARKS]
    inputs += [root / "data" / "results" / f"{m}_{b}_{c}.json" for m in MODELS for b in BENCHMARKS for c in RAW_CONDITIONS]
    inputs += [previous_dir / "parser_disagreements.csv", current_dir / "parser_disagreements.csv"]
    input_hashes = {str(path.relative_to(root)): _sha256(path) for path in inputs}

    records = _response_records(root, previous_dir, current_dir)
    rejected, response_stats = _write_rejection_analysis(out, records)
    selected, sampling_report = _sample(records, seed=42)
    blinded, private = _blind_sample(selected)
    blind_bytes = (json.dumps(blinded, ensure_ascii=False, indent=2) + "\n").encode("utf-8")
    (out / "blinded_examples.json").write_bytes(blind_bytes)
    dataset_hash = sha256_bytes(blind_bytes)
    private_payload = {"dataset_version_sha256": dataset_hash, "sample_metadata": private}
    (out / "private_sample_metadata.json").write_text(json.dumps(private_payload, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    schema = _annotation_schema(dataset_hash)
    (out / "annotation_schema.json").write_text(json.dumps(schema, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "annotation_instructions.md").write_text(_annotation_instructions(), encoding="utf-8")
    (out / "future_protocol_recommendations.md").write_text(_future_recommendations(), encoding="utf-8")
    (out / "annotation_review.html").write_text(_html_document(blinded, dataset_hash), encoding="utf-8")
    sampling_manifest = {
        "manifest_version": "phase2c-sampling-v1", "seed": 42,
        "created_utc": datetime.now(timezone.utc).isoformat(),
        "dataset_version_sha256": dataset_hash,
        "phase2b_parser_version": "strict-final-marker-v2+relaxed-terminal-v2",
        "response_population_n": len(records), "rejected_population_n": len(rejected),
        "sample_size": len(blinded), "sample_design": sampling_report,
        "population_transition_counts_by_model_benchmark": sampling_report["cells"],
        "input_file_hashes": input_hashes,
        "phase2b_output_hashes_before_and_after": {"before": prior_hashes},
        "human_annotations_present": False,
        "inference_performed": False,
        "analysis_caveat": "Weighted estimands are response-population estimates under recorded stratified inclusion probabilities. Repeated question IDs across conditions are flagged; question-level inference should account for clustering.",
    }
    current_after = {str(path.relative_to(current_dir)): _sha256(path) for path in current_dir.rglob("*") if path.is_file()}
    phase2b_unchanged = current_after == prior_hashes
    sampling_manifest["phase2b_outputs_unchanged"] = phase2b_unchanged
    sampling_manifest["phase2b_output_hashes_before_and_after"]["after"] = current_after
    (out / "sampling_manifest.json").write_text(json.dumps(sampling_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (out / "PHASE_2C_SUMMARY.md").write_text(_summary(response_stats, rejected, sampling_report, dataset_hash, phase2b_unchanged), encoding="utf-8")
    result_hashes = {name: _sha256(out / name) for name in OUTPUT_FILES if (out / name).exists()}
    sampling_manifest["phase2c_output_hashes"] = result_hashes
    (out / "sampling_manifest.json").write_text(json.dumps(sampling_manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    archive = _create_zip(root, out)
    return {"response_stats": response_stats, "rejection_rows": rejected, "sampling_manifest": sampling_manifest,
            "blinded_examples": blinded, "private_sample_metadata": private, "archive": archive,
            "phase2b_unchanged": phase2b_unchanged}


if __name__ == "__main__":
    result = run_phase2c()
    print(f"Phase 2C prepared: {result['response_stats']['response_count']} responses; "
          f"{result['response_stats']['rejected_count']} Phase 2B rejections; "
          f"{len(result['blinded_examples'])} blinded annotations; archive {result['archive']}")

