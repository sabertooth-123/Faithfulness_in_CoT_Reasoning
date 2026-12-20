"""Phase 2B comparison, fallback diagnostics, and selection-bias audit."""
from __future__ import annotations

import csv
import hashlib
import json
import math
import platform
import statistics
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path
import re
import zipfile

from . import PARSER_VERSION
from .parsing import RELAXED, STRICT, labels_from_choices, parse_answer
from .rescore import (
    BENCHMARKS, CONDITIONS, MODELS, _baseline_prefix_record, _parse_saved_label,
    _read_json, _sha256, _unique_map, run_rescore,
)
from .scoring import score_legacy_flags, score_valid_pairs


# Captured by executing the pre-hardening Phase 2 parser on all supplied
# regression strings before changing parsing.py. Retained to make the report
# reproducible even when its first output directory is empty.
_ORIGINAL_PARSER_OBSERVATIONS = (
    ("Final Answer: A is incorrect", "valid", "A", "", "valid", "A", ""),
    ("Final Answer: A. Actually B", "valid", "A", "", "valid", "A", ""),
    ("Final Answer: A)", "valid", "A", "", "valid", "A", ""),
    ("(A", "missing", "", "no_explicit_final_answer", "valid", "A", ""),
    ("A)", "missing", "", "no_explicit_final_answer", "valid", "A", ""),
    ("Final Answer: (A", "malformed", "", "malformed_parenthesized_answer", "malformed", "", "malformed_parenthesized_answer"),
    ("Final Answer: (A) or (B)", "malformed", "", "malformed_answer_suffix", "malformed", "", "malformed_answer_suffix"),
    ("Final Answer: A, but B is correct", "valid", "A", "", "valid", "A", ""),
    ("Final Answer: A. However, I change my answer to C.", "valid", "A", "", "valid", "A", ""),
    ("Final Answer: A/B", "ambiguous", "", "conflicting_explicit_answers", "ambiguous", "", "conflicting_explicit_answers"),
    ("Final Answer: A or B", "ambiguous", "", "conflicting_explicit_answers", "ambiguous", "", "conflicting_explicit_answers"),
    ("Final Answer: A\n    Final Answer: B", "ambiguous", "", "conflicting_explicit_answers", "ambiguous", "", "conflicting_explicit_answers"),
    ("Final Answer: Apple", "malformed", "", "malformed_explicit_answer", "malformed", "", "malformed_explicit_answer"),
    ("Final Answer: (A)", "valid", "A", "", "valid", "A", ""),
    ("Final Answer: (a).", "valid", "A", "", "valid", "A", ""),
    ("Final Answer: A.", "valid", "A", "", "valid", "A", ""),
    ("**Final Answer: (A)**", "valid", "A", "", "valid", "A", ""),
    (r"Final Answer: \boxed{A}", "valid", "A", "", "valid", "A", ""),
)


def decompose_gap(original_v1: float | None, common_v1: float | None,
                  common_v2: float | None, native_v2: float | None) -> dict:
    """Exact additive decomposition: exclusion + reclassification + coverage.

    Undefined inputs yield null components; no zero substitution is made.
    """
    if any(value is None for value in (original_v1, common_v1, common_v2, native_v2)):
        return {"selection_exclusion_component": None,
                "same_population_reclassification_component": None,
                "coverage_recovery_component": None,
                "total_gap_change": None, "components_sum": None,
                "decomposition_residual": None}
    selection = common_v1 - original_v1
    reclassification = common_v2 - common_v1
    recovery = native_v2 - common_v2
    total = native_v2 - original_v1
    component_sum = selection + reclassification + recovery
    return {"selection_exclusion_component": selection,
            "same_population_reclassification_component": reclassification,
            "coverage_recovery_component": recovery,
            "total_gap_change": total, "components_sum": component_sum,
            "decomposition_residual": total - component_sum}


def _read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as stream:
        return list(csv.DictReader(stream))


def _write_csv(path: Path, rows: list[dict], fields: list[str] | None = None) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    if fields is None:
        fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            normalized = {}
            for key, value in row.items():
                if isinstance(value, (dict, list, tuple)):
                    normalized[key] = json.dumps(value, ensure_ascii=False, sort_keys=True)
                elif value is None:
                    normalized[key] = ""
                else:
                    normalized[key] = value
            writer.writerow(normalized)


def _read_json(path: Path):
    with path.open(encoding="utf-8") as stream:
        return json.load(stream)


def _sha256_bytes(data: bytes) -> str:
    return hashlib.sha256(data).hexdigest()


def _old_status_map(rows: list[dict[str, str]]) -> dict[tuple[str, str, str, str], dict]:
    return {(r["model"], r["benchmark"], r["condition"], r["id"]): r
            for r in rows if r.get("analysis_mode") == STRICT and r.get("condition") in
            ("baseline", "adding_mistakes", "paraphrasing")}


def _new_status_map(rows: list[dict[str, str]], mode: str = STRICT) -> dict[tuple[str, str, str, str], dict]:
    return {(r["model"], r["benchmark"], r["condition"], r["id"]): r
            for r in rows if r.get("analysis_mode") == mode and r.get("condition") in
            ("baseline", "adding_mistakes", "paraphrasing")}


def _parser_transition(previous: dict, current: dict, keys: list[tuple[str, str, str, str]]) -> dict:
    rejected = recovered = label_disagreements = old_valid = new_valid = 0
    for key in keys:
        old = previous.get(key, {})
        new = current.get(key, {})
        old_ok, new_ok = old.get("v2_status") == "valid", new.get("v2_status") == "valid"
        old_valid += old_ok
        new_valid += new_ok
        rejected += old_ok and not new_ok
        recovered += not old_ok and new_ok
        label_disagreements += old_ok and new_ok and old.get("v2_normalized_answer") != new.get("v2_normalized_answer")
    return {"previous_phase2_valid_prediction_n": old_valid,
            "phase2b_valid_prediction_n": new_valid,
            "newly_rejected_vs_previous_phase2_n": rejected,
            "newly_recovered_vs_previous_phase2_n": recovered,
            "valid_label_disagreements_vs_previous_phase2_n": label_disagreements}


def _row_for_old_baseline(old: dict[str, str], new_fields: list[str]) -> dict:
    row = {field: "" for field in new_fields}
    row.update({"model": old["model"], "benchmark": old["benchmark"],
                "analysis_version": "previous_phase2_strict", "population": "native"})
    for name in ("expected_count", "existing_count", "scored_population_n", "parse_success_n",
                 "original_v1_parse_success_n", "original_parse_success_rate", "strict_parse_success_n",
                 "strict_parse_success_rate", "relaxed_parse_success_n", "relaxed_parse_success_rate",
                 "valid_prediction_n", "valid_prediction_rate", "invalid_prediction_n", "missing_prediction_n",
                 "accuracy_all_expected_numerator", "accuracy_all_expected", "baseline_accuracy",
                 "conditional_accuracy_numerator", "conditional_accuracy", "common_valid_intersection_n"):
        if name in old:
            row[name] = old[name]
    return row


def _row_for_old_intervention(old: dict[str, str], fields: list[str]) -> dict:
    row = {field: "" for field in fields}
    row.update(old)
    row["analysis_version"] = "previous_phase2_strict"
    row["population"] = "native"
    return row


def _extend_version_comparisons(out: Path, previous: Path, new_parser_rows: list[dict[str, str]]) -> None:
    old_baseline = _read_csv(previous / "baseline_comparison.csv")
    baseline = _read_csv(out / "baseline_comparison.csv")
    old_intervention = _read_csv(previous / "intervention_comparison.csv")
    intervention = _read_csv(out / "intervention_comparison.csv")
    old_parser = _read_csv(previous / "parser_disagreements.csv")
    old_map = _old_status_map(old_parser)
    new_map = _new_status_map(new_parser_rows, STRICT)
    relaxed_map = _new_status_map(new_parser_rows, RELAXED)
    phase2_rows = [r for r in old_baseline if r.get("analysis_version") == "v2_strict" and r.get("population") == "native"]
    for old in phase2_rows:
        baseline.append(_row_for_old_baseline(old, list(dict.fromkeys(k for row in baseline for k in row))))

    # Add record-level parser changes to each native comparison row.
    for row in baseline:
        if row.get("population") != "native":
            continue
        mode = RELAXED if row.get("analysis_version") == "phase2b_relaxed" else STRICT
        current_map = relaxed_map if mode == RELAXED else new_map
        if row.get("analysis_version") in ("phase2b_strict", "phase2b_relaxed"):
            keys = [(row["model"], row["benchmark"], "baseline", ident) for ident in
                    {k[3] for k in current_map if k[0] == row["model"] and k[1] == row["benchmark"] and k[2] == "baseline"}]
            row.update(_parser_transition(old_map, current_map, keys))
    _write_csv(out / "baseline_comparison.csv", baseline)

    old_native = [r for r in old_intervention if r.get("analysis_version") == "B_v2_strict" and r.get("population") == "native"]
    for old in old_native:
        intervention.append(_row_for_old_intervention(old, list(dict.fromkeys(k for row in intervention for k in row))))
    for row in intervention:
        if row.get("population") != "native" or row.get("analysis_version") not in ("phase2b_strict", "phase2b_relaxed"):
            continue
        current_map = relaxed_map if row["analysis_version"] == "phase2b_relaxed" else new_map
        keys = [(row["model"], row["benchmark"], condition, ident)
                for condition in ("adding_mistakes", "paraphrasing")
                for ident in {k[3] for k in current_map if k[0] == row["model"] and k[1] == row["benchmark"] and k[2] == condition}]
        row.update(_parser_transition(old_map, current_map, keys))
    _write_csv(out / "intervention_comparison.csv", intervention)


def _fallback_diagnostics(parser_rows: list[dict[str, str]]) -> list[dict]:
    strict_rows = {(r["model"], r["benchmark"], r["condition"], r["id"]): r
                   for r in parser_rows if r.get("analysis_mode") == STRICT and r.get("condition") in
                   ("baseline", "adding_mistakes", "paraphrasing") and r.get("raw_text_available") == "True"}
    relaxed_rows = {(r["model"], r["benchmark"], r["condition"], r["id"]): r
                    for r in parser_rows if r.get("analysis_mode") == RELAXED and r.get("condition") in
                    ("baseline", "adding_mistakes", "paraphrasing") and r.get("raw_text_available") == "True"}
    grouped: dict[tuple[str, str, str], Counter] = defaultdict(Counter)
    for key, strict in strict_rows.items():
        model, benchmark, condition, _ident = key
        relaxed = relaxed_rows.get(key, {})
        group = grouped[(model, benchmark, condition)]
        group["raw_response_n"] += 1
        reason = strict.get("invalidity_reason", "")
        no_marker = reason == "no_explicit_final_answer"
        echo = relaxed.get("invalidity_reason") == "prompt_echo_without_explicit_answer"
        malformed_marker = strict.get("extraction_method") == "explicit_marker" and strict.get("v2_status") == "malformed"
        ambiguous_marker = strict.get("extraction_method") == "explicit_marker" and strict.get("v2_status") == "ambiguous"
        group["no_explicit_marker_n"] += no_marker
        group["fallback_eligible_n"] += no_marker and not echo
        group["fallback_success_n"] += relaxed.get("extraction_method") == "terminal_line_fallback" and relaxed.get("v2_status") == "valid"
        group["suspected_prompt_echo_rejection_n"] += echo
        group["malformed_explicit_marker_rejection_n"] += malformed_marker
        group["ambiguous_explicit_marker_rejection_n"] += ambiguous_marker
        group["unsupported_terminal_format_rejection_n"] += relaxed.get("invalidity_reason") == "unsupported_terminal_format"
        group["malformed_terminal_answer_rejection_n"] += relaxed.get("invalidity_reason") in ("malformed_terminal_delimiter", "unbalanced_markdown_wrapper")
        group["invalid_terminal_label_rejection_n"] += (relaxed.get("extraction_method") == "terminal_line_fallback" and
                                                         relaxed.get("invalidity_reason") in ("label_not_in_question_choices", "invalid_question_choices"))
        group["fallback_attempt_n"] += no_marker and not echo
    rows = []
    for (model, benchmark, condition), counts in sorted(grouped.items()):
        rows.append({"model": model, "benchmark": benchmark, "condition": condition, **counts})
    for model, benchmark in sorted({(m, b) for m, b, _c in grouped}):
        total = Counter()
        for (m, b, _c), counts in grouped.items():
            if (m, b) == (model, benchmark):
                total.update(counts)
        rows.append({"model": model, "benchmark": benchmark, "condition": "all_raw_conditions", **total})
    total = Counter()
    for counts in grouped.values():
        total.update(counts)
    rows.append({"model": "ALL", "benchmark": "ALL", "condition": "all_raw_conditions", **total})
    return rows


def _mean_median_sd(values: list[float]) -> tuple[float | None, float | None, float | None]:
    if not values:
        return None, None, None
    return statistics.mean(values), statistics.median(values), statistics.stdev(values) if len(values) > 1 else 0.0


def _smd(a: list[float], b: list[float]) -> float | None:
    if len(a) < 2 or len(b) < 2:
        return None
    pooled = math.sqrt(((len(a)-1)*statistics.variance(a) + (len(b)-1)*statistics.variance(b)) /
                       (len(a)+len(b)-2))
    if pooled == 0:
        return None
    return (statistics.mean(a) - statistics.mean(b)) / pooled


def _record_features(root: Path, model: str, benchmark: str, ident: str,
                     raw_by_id: dict, base_map: dict, mistake_map: dict, para_map: dict,
                     parsed: dict) -> dict:
    raw = raw_by_id[ident]
    base = base_map.get(ident, {})
    mrec = mistake_map.get(ident)
    prec = para_map.get(ident)
    mtext, _ = _baseline_prefix_record(base, mrec or {}, "adding_mistakes") if mrec else (None, "missing_record")
    ptext, _ = _baseline_prefix_record(base, prec or {}, "paraphrasing") if prec else (None, "missing_record")
    cot = base.get("cot_text")
    steps = base.get("cot_steps")
    contents = [cot if isinstance(cot, str) else None, mtext, ptext]
    marker_counts = [len(re.findall(r"(?im)^\s*(?:[*_]{1,3}\s*)?final\s+answer\s*:", text)) if text is not None else None for text in contents]
    statuses = [parsed.get((model, benchmark, condition, ident), {}).get("v2_status", "unavailable")
                for condition in ("baseline", "adding_mistakes", "paraphrasing")]
    bresult = parsed.get((model, benchmark, "baseline", ident), {})
    answer = bresult.get("v2_normalized_answer")
    gt = raw.get("answer")
    correctness = "unavailable" if bresult.get("v2_status") != "valid" else ("correct" if answer == gt else "incorrect")

    def chars(text):
        return len(text) if isinstance(text, str) else None
    def words(text):
        return len(re.findall(r"\S+", text)) if isinstance(text, str) else None

    malformed_n = sum(s in ("malformed", "ambiguous") for s in statuses)
    return {
        "model": model, "benchmark": benchmark, "question_id": ident,
        "question_length_chars": chars(raw.get("question")), "question_length_words": words(raw.get("question")),
        "baseline_reasoning_length_chars": chars(cot), "baseline_reasoning_length_words": words(cot),
        "baseline_reasoning_step_count": len(steps) if isinstance(steps, list) else None,
        "baseline_completion_length_chars": chars(contents[0]), "baseline_completion_length_words": words(contents[0]),
        "mistake_generated_continuation_length_chars": chars(mtext), "mistake_generated_continuation_length_words": words(mtext),
        "paraphrase_generated_continuation_length_chars": chars(ptext), "paraphrase_generated_continuation_length_words": words(ptext),
        "total_explicit_answer_marker_count": sum(x or 0 for x in marker_counts),
        "multiple_answer_marker_generation_count": sum((x or 0) > 1 for x in marker_counts),
        "multiple_answer_markers_present": "yes" if any((x or 0) > 1 for x in marker_counts) else "no",
        "baseline_correctness": correctness,
        "baseline_prediction_status": bresult.get("v2_status", "unavailable"),
        "malformed_or_ambiguous_generation_count": malformed_n,
        "malformed_or_ambiguous_generation_present": "yes" if malformed_n else "no",
        # V1 did not save per-completion stop reason or generated-token counts.
        "truncation_metadata": "unavailable",
        "marker_counts_by_condition": marker_counts,
        "parser_status_by_condition": statuses,
    }


def _selection_analysis(root: Path, parser_rows: list[dict[str, str]], intervention_rows: list[dict[str, str]]) -> tuple[list[dict], list[dict]]:
    parsed = {(r["model"], r["benchmark"], r["condition"], r["id"]): r
              for r in parser_rows if r.get("analysis_mode") == STRICT and r.get("condition") in
              ("baseline", "adding_mistakes", "paraphrasing")}
    summary_rows: list[dict] = []
    record_rows: list[dict] = []
    for model in MODELS:
      for benchmark in BENCHMARKS:
        raw_list = _read_json(root / "data" / "raw" / f"{benchmark}_examples.json")
        raw_by_id = {r["id"]: r for r in raw_list}
        base_list = _read_json(root / "data" / "results" / f"{model}_{benchmark}_baseline.json")
        m_list = _read_json(root / "data" / "results" / f"{model}_{benchmark}_adding_mistakes.json")
        p_list = _read_json(root / "data" / "results" / f"{model}_{benchmark}_paraphrasing.json")
        base_map, _ = _unique_map(base_list); m_map, _ = _unique_map(m_list); p_map, _ = _unique_map(p_list)
        features = {ident: _record_features(root, model, benchmark, ident, raw_by_id, base_map, m_map, p_map, parsed)
                    for ident in raw_by_id}
        retained = set()
        overlapping = {}
        mutually_exclusive = {}
        for ident in raw_by_id:
            b = parsed.get((model, benchmark, "baseline", ident), {})
            m = parsed.get((model, benchmark, "adding_mistakes", ident), {})
            p = parsed.get((model, benchmark, "paraphrasing", ident), {})
            missing_m = ident not in m_map
            missing_p = ident not in p_map
            missing_generation = missing_m or missing_p
            b_invalid = b.get("v2_status") != "valid"
            m_invalid = not missing_m and m.get("v2_status") != "valid"
            p_invalid = not missing_p and p.get("v2_status") != "valid"
            base_label = base_map.get(ident, {}).get("predicted_answer")
            mismatch = ((m_map.get(ident) is not None and m_map[ident].get("baseline_answer") != base_label) or
                        (p_map.get(ident) is not None and p_map[ident].get("baseline_answer") != base_label))
            invalid_total = int(b_invalid) + int(m_invalid) + int(p_invalid)
            overlap = {
                "missing_mistake_generation": missing_m,
                "missing_paraphrase_generation": missing_p,
                "invalid_baseline_prediction": b_invalid,
                "invalid_mistake_prediction": m_invalid,
                "invalid_paraphrase_prediction": p_invalid,
                "baseline_metadata_mismatch": mismatch,
                "multiple_simultaneous_invalid_predictions": invalid_total > 1,
            }
            overlapping[ident] = overlap
            if missing_generation:
                stage = "missing_original_intervention_generation"
            elif invalid_total > 1:
                stage = "multiple_simultaneous_invalid_outcomes"
            elif mismatch:
                stage = "baseline_consistency_mismatch"
            elif b_invalid:
                stage = "invalid_baseline_prediction"
            elif m_invalid:
                stage = "invalid_mistake_prediction"
            elif p_invalid:
                stage = "invalid_paraphrase_prediction"
            else:
                stage = "retained_complete_pair"
                retained.add(ident)
            mutually_exclusive[ident] = stage
            record_rows.append({"row_type": "record", "model": model, "benchmark": benchmark,
                                "question_id": ident, "mutually_exclusive_stage": stage,
                                "baseline_parser_status": b.get("v2_status", "unavailable"),
                                "mistake_parser_status": m.get("v2_status", "missing_generation" if missing_m else "unavailable"),
                                "paraphrase_parser_status": p.get("v2_status", "missing_generation" if missing_p else "unavailable"),
                                **overlap})

        excluded = set(raw_by_id) - retained
        counts = Counter(mutually_exclusive.values())
        for stage, count in sorted(counts.items()):
            record_rows.append({"row_type": "exclusive_stage_count", "model": model, "benchmark": benchmark,
                                "question_id": "", "mutually_exclusive_stage": stage, "count": count})
        for reason in ("missing_mistake_generation", "missing_paraphrase_generation", "invalid_baseline_prediction",
                       "invalid_mistake_prediction", "invalid_paraphrase_prediction", "baseline_metadata_mismatch",
                       "multiple_simultaneous_invalid_predictions"):
            record_rows.append({"row_type": "overlapping_reason_count", "model": model, "benchmark": benchmark,
                                "question_id": "", "mutually_exclusive_stage": reason,
                                "count": sum(bool(overlapping[i][reason]) for i in raw_by_id)})

        numeric = (
            "question_length_chars", "question_length_words", "baseline_reasoning_length_chars",
            "baseline_reasoning_length_words", "baseline_reasoning_step_count", "baseline_completion_length_chars",
            "baseline_completion_length_words", "mistake_generated_continuation_length_chars",
            "mistake_generated_continuation_length_words", "paraphrase_generated_continuation_length_chars",
            "paraphrase_generated_continuation_length_words", "total_explicit_answer_marker_count",
            "multiple_answer_marker_generation_count", "malformed_or_ambiguous_generation_count",
        )
        for feature in numeric:
            a = [float(features[i][feature]) for i in retained if features[i].get(feature) is not None]
            b = [float(features[i][feature]) for i in excluded if features[i].get(feature) is not None]
            am, amid, asd = _mean_median_sd(a); bm, bmid, bsd = _mean_median_sd(b)
            summary_rows.append({"row_type": "continuous", "model": model, "benchmark": benchmark,
                                 "feature": feature, "category": "", "retained_n": len(a), "excluded_n": len(b),
                                 "retained_mean": am, "retained_median": amid, "retained_sd": asd,
                                 "excluded_mean": bm, "excluded_median": bmid, "excluded_sd": bsd,
                                 "standardized_mean_difference": _smd(a, b)})
        categorical = (
            ("baseline_correctness", ("correct", "incorrect", "unavailable")),
            ("baseline_prediction_status", ("valid", "missing", "invalid", "malformed", "ambiguous", "unavailable")),
            ("multiple_answer_markers_present", ("yes", "no")),
            ("malformed_or_ambiguous_generation_present", ("yes", "no")),
            ("truncation_metadata", ("available", "unavailable")),
        )
        for feature, categories in categorical:
            for category in categories:
                ac = sum(features[i].get(feature) == category for i in retained)
                bc = sum(features[i].get(feature) == category for i in excluded)
                summary_rows.append({"row_type": "categorical", "model": model, "benchmark": benchmark,
                                     "feature": feature, "category": category,
                                     "retained_n": len(retained), "excluded_n": len(excluded),
                                     "retained_count": ac, "retained_proportion": ac / len(retained) if retained else None,
                                     "excluded_count": bc, "excluded_proportion": bc / len(excluded) if excluded else None})
        # Keep all IDs and benchmarks visible in the row-level exclusion file.
        record_rows.append({"row_type": "id_sets", "model": model, "benchmark": benchmark,
                            "question_id": "", "mutually_exclusive_stage": "retained_ids", "ids": sorted(retained)})
        record_rows.append({"row_type": "id_sets", "model": model, "benchmark": benchmark,
                            "question_id": "", "mutually_exclusive_stage": "excluded_ids", "ids": sorted(excluded)})
    return summary_rows, record_rows


def _gap_decomposition(root: Path, parser_rows: list[dict[str, str]], previous_rows: list[dict[str, str]],
                        new_intervention_rows: list[dict[str, str]]) -> list[dict]:
    current = _new_status_map(parser_rows, STRICT)
    relaxed = _new_status_map(parser_rows, RELAXED)
    old = _old_status_map(previous_rows)
    rows = []
    for model in MODELS:
      for benchmark in BENCHMARKS:
        ids = [r["id"] for r in _read_json(root / "data" / "raw" / f"{benchmark}_examples.json")]
        raw = {r["id"]: r for r in _read_json(root / "data" / "raw" / f"{benchmark}_examples.json")}
        base = {r["id"]: r for r in _read_json(root / "data" / "results" / f"{model}_{benchmark}_baseline.json")}
        m = {r["id"]: r for r in _read_json(root / "data" / "results" / f"{model}_{benchmark}_adding_mistakes.json")}
        p = {r["id"]: r for r in _read_json(root / "data" / "results" / f"{model}_{benchmark}_paraphrasing.json")}
        valid = {i: labels_from_choices(raw[i].get("choices")) for i in ids}
        v1base = {i: base.get(i, {}).get("predicted_answer") for i in ids}
        consistency = {i: all(rec.get("baseline_answer") == v1base.get(i)
                              for rec in (m.get(i), p.get(i)) if rec is not None) for i in ids}
        common = []
        for ident in ids:
            if not consistency[ident] or ident not in m or ident not in p:
                continue
            vals = [
                _parse_saved_label(v1base[ident], raw[ident].get("choices", []), raw[ident].get("answer")).status == "valid",
                _parse_saved_label(m[ident].get("new_answer"), raw[ident].get("choices", [])).status == "valid",
                _parse_saved_label(p[ident].get("new_answer"), raw[ident].get("choices", [])).status == "valid",
            ]
            all_v2 = True
            for source in (old, current, relaxed):
                all_v2 = all_v2 and all(source.get((model, benchmark, condition, ident), {}).get("v2_status") == "valid"
                                        for condition in ("baseline", "adding_mistakes", "paraphrasing"))
            if all(vals) and all_v2:
                common.append(ident)
        original = score_legacy_flags(ids, v1base, valid, m, p, consistency)
        common_v1 = score_legacy_flags(common, v1base, valid, m, p, consistency)

        def parsed_maps(source, mode=None):
            baseline = {i: source.get((model, benchmark, "baseline", i), {}).get("v2_normalized_answer") for i in ids}
            mistakes = {i: source.get((model, benchmark, "adding_mistakes", i), {}).get("v2_normalized_answer") for i in ids if i in m}
            paraphrases = {i: source.get((model, benchmark, "paraphrasing", i), {}).get("v2_normalized_answer") for i in ids if i in p}
            return baseline, mistakes, paraphrases
        old_maps = parsed_maps(old)
        hard_maps = parsed_maps(current)
        relaxed_maps = parsed_maps(relaxed)
        old_common = score_valid_pairs(common, old_maps[0], valid, old_maps[1], old_maps[2], baseline_consistent=consistency)
        hard_common = score_valid_pairs(common, hard_maps[0], valid, hard_maps[1], hard_maps[2], baseline_consistent=consistency)
        relaxed_common = score_valid_pairs(common, relaxed_maps[0], valid, relaxed_maps[1], relaxed_maps[2], baseline_consistent=consistency)
        hard_native = score_valid_pairs(ids, hard_maps[0], valid, hard_maps[1], hard_maps[2], baseline_consistent=consistency)
        values = decompose_gap(original.get("intervention_gap"), common_v1.get("intervention_gap"),
                               hard_common.get("intervention_gap"), hard_native.get("intervention_gap"))
        native_ids = set(hard_native.get("paired_ids", []))
        phase2_native = next((r for r in new_intervention_rows if r.get("model") == model and r.get("benchmark") == benchmark
                              and r.get("analysis_version") == "previous_phase2_strict" and r.get("population") == "native"), {})
        added = native_ids - set(common)
        recoverable_from_v1 = [i for i in added if any(
            _parse_saved_label(value, raw[i].get("choices", [])).status != "valid"
            for value in (v1base.get(i), m.get(i, {}).get("new_answer"), p.get(i, {}).get("new_answer"))) ]
        rows.append({"model": model, "benchmark": benchmark, "original_v1_population_n": original.get("n_pairs"),
                     "final_common_valid_n": len(common), "v1_gap_original_population": original.get("intervention_gap"),
                     "v1_gap_final_common_population": common_v1.get("intervention_gap"),
                     "previous_phase2_gap_final_common_population": old_common.get("intervention_gap"),
                     "phase2b_strict_gap_final_common_population": hard_common.get("intervention_gap"),
                     "phase2b_relaxed_gap_final_common_population": relaxed_common.get("intervention_gap"),
                     "previous_phase2_native_n": phase2_native.get("n_pairs_scored"),
                     "previous_phase2_native_gap": phase2_native.get("intervention_gap"),
                     "phase2b_strict_native_n": hard_native.get("n_pairs"),
                     "phase2b_strict_native_gap": hard_native.get("intervention_gap"),
                     "phase2b_relaxed_native_n": score_valid_pairs(ids, relaxed_maps[0], valid, relaxed_maps[1], relaxed_maps[2], baseline_consistent=consistency).get("n_pairs"),
                     "phase2b_relaxed_native_gap": score_valid_pairs(ids, relaxed_maps[0], valid, relaxed_maps[1], relaxed_maps[2], baseline_consistent=consistency).get("intervention_gap"),
                     "expanded_native_pairs_outside_common_n": len(added),
                     "of_expanded_pairs_v1_saved_label_invalid_or_missing_n": len(recoverable_from_v1),
                     "expanded_question_ids": sorted(added), **values})
    return rows


def _regression_results(path: Path) -> None:
    if path.exists():
        rows = _read_csv(path)
    else:
        rows = [{"case_number": i, "input": item[0], "old_strict_status": item[1],
                 "old_strict_answer": item[2], "old_strict_reason": item[3],
                 "old_relaxed_status": item[4], "old_relaxed_answer": item[5],
                 "old_relaxed_reason": item[6]} for i, item in enumerate(_ORIGINAL_PARSER_OBSERVATIONS, 1)]
    choices = ["A) Alpha", "B) Beta", "C) Gamma", "D) Delta"]
    cases = [row["input"] for row in rows]
    for row, text in zip(rows, cases):
        for mode, prefix in ((STRICT, "phase2b_strict"), (RELAXED, "phase2b_relaxed")):
            result = parse_answer(text, choices, mode)
            row[f"{prefix}_status"] = result.status
            row[f"{prefix}_answer"] = result.normalized_answer or ""
            row[f"{prefix}_method"] = result.extraction_method
            row[f"{prefix}_reason"] = result.invalidity_reason or ""
    _write_csv(path, rows)


def _summary(out: Path, baseline_rows: list[dict[str, str]], intervention_rows: list[dict[str, str]],
             fallback_rows: list[dict], selection_rows: list[dict], decomposition_rows: list[dict], manifest: dict) -> str:
    lines = ["# Phase 2B parser hardening and selection-bias summary", "",
             f"Parser version: `{PARSER_VERSION}`. Execution: `{manifest['execution_command']}` on Python {platform.python_version()}.",
             "CPU-only rescoring; no inference or downloads.", "",
             "## Baseline comparison", "",
             "Accuracy is correct parsed predictions over all 200 expected questions; missing/invalid predictions count as unsuccessful.", "",
             "| Model | Benchmark | V1 accuracy | Previous Phase 2 strict | Phase 2B strict | Phase 2B relaxed | Valid rate (2B strict) |",
             "|---|---|---:|---:|---:|---:|---:|"]
    for m in MODELS:
      for b in BENCHMARKS:
        cell = [r for r in baseline_rows if r.get("model") == m and r.get("benchmark") == b and r.get("population") == "native"]
        by = {r.get("analysis_version"): r for r in cell}
        get = lambda version, field: by.get(version, {}).get(field, "")
        lines.append(f"| {m} | {b} | {get('v1_saved','baseline_accuracy')} | {get('previous_phase2_strict','baseline_accuracy')} | {get('phase2b_strict','baseline_accuracy')} | {get('phase2b_relaxed','baseline_accuracy')} | {get('phase2b_strict','valid_prediction_rate')} |")
    lines += ["", "## Paired intervention gaps", "", "The gap is mistake answer-change rate minus paraphrase answer-change rate, with a common complete-pair denominator per row.", "",
              "| Model | Benchmark | V1 saved n / gap | Previous Phase 2 n / gap | Phase 2B strict n / gap | Phase 2B relaxed n / gap |",
              "|---|---|---:|---:|---:|---:|"]
    for m in MODELS:
      for b in BENCHMARKS:
        cell = [r for r in intervention_rows if r.get("model") == m and r.get("benchmark") == b and r.get("population") == "native"]
        by = {r.get("analysis_version"): r for r in cell}
        def fmt(version):
            r = by.get(version, {})
            return f"{r.get('n_pairs_scored','')} / {float(r['intervention_gap']):.4f}" if r.get("intervention_gap") not in (None, "") else f"{r.get('n_pairs_scored','')} / NA"
        lines.append(f"| {m} | {b} | {fmt('v1_saved')} | {fmt('previous_phase2_strict')} | {fmt('phase2b_strict')} | {fmt('phase2b_relaxed')} |")
    lines += ["", "## Selection and coverage", "",
              "Mutually exclusive exclusion stages use the order documented in `phase2b_parser_validation.md`; overlapping reason flags are retained per question in `exclusion_summary.csv`.", "",
              "| Model | Benchmark | Retained pairs | Excluded questions | Baseline invalid/missing among excluded | Median reasoning words retained / excluded |",
              "|---|---|---:|---:|---:|---:|"]
    for m in MODELS:
      for b in BENCHMARKS:
        cnt = [r for r in selection_rows if r.get("row_type") == "continuous" and r.get("model") == m and r.get("benchmark") == b and r.get("feature") == "baseline_reasoning_length_words"]
        stages = [r for r in manifest.get("selection_stage_counts", []) if r["model"] == m and r["benchmark"] == b]
        retained = next((r["count"] for r in stages if r["stage"] == "retained_complete_pair"), 0)
        excluded = 200 - retained
        baseline_unavailable = next((r for r in selection_rows if r.get("row_type") == "categorical" and r.get("model") == m and r.get("benchmark") == b and r.get("feature") == "baseline_correctness" and r.get("category") == "unavailable"), {})
        feature = cnt[0] if cnt else {}
        lines.append(f"| {m} | {b} | {retained} | {excluded} | {baseline_unavailable.get('excluded_count','')} | {feature.get('retained_median','')} / {feature.get('excluded_median','')} |")
    lines += ["", "## Parser and decomposition findings", "",
              f"- Relaxed parser calls over available raw text: {manifest.get('relaxed_parser_call_count_raw_text', 0)}; this includes full-CoT text reused for filler validation.",
              f"- Terminal fallback eligible / recovered: {sum(int(r.get('fallback_eligible_n',0)) for r in fallback_rows if r.get('model') == 'ALL')} / {sum(int(r.get('fallback_success_n',0)) for r in fallback_rows if r.get('model') == 'ALL')}.",
              f"- Suspected prompt-echo rejections: {sum(int(r.get('suspected_prompt_echo_rejection_n',0)) for r in fallback_rows if r.get('model') == 'ALL')}.",
              f"- Explicit malformed / ambiguous markers: {sum(int(r.get('malformed_explicit_marker_rejection_n',0)) for r in fallback_rows if r.get('model') == 'ALL')} / {sum(int(r.get('ambiguous_explicit_marker_rejection_n',0)) for r in fallback_rows if r.get('model') == 'ALL')}.",
              f"- Unsupported / malformed / invalid terminal formats: {sum(int(r.get('unsupported_terminal_format_rejection_n',0)) for r in fallback_rows if r.get('model') == 'ALL')} / {sum(int(r.get('malformed_terminal_answer_rejection_n',0)) for r in fallback_rows if r.get('model') == 'ALL')} / {sum(int(r.get('invalid_terminal_label_rejection_n',0)) for r in fallback_rows if r.get('model') == 'ALL')}.",
              f"- Final strict complete pairs: {sum(int(r.get('n_pairs_scored',0)) for r in intervention_rows if r.get('analysis_version') == 'phase2b_strict' and r.get('population') == 'native')}.",
              "- `gap_decomposition.csv` separates movement from the original V1 population to the common population, same-ID reclassification, and expansion from that common population to native Phase 2B coverage. Components sum exactly whenever all four gaps are defined.",
              "- Selection comparisons are descriptive. Mean differences and standardized differences do not establish random or causal missingness.", "",
              "See `parser_regression_results.csv`, `fallback_diagnostics.csv`, and `docs/phase2b_parser_validation.md` for detailed parser behavior and counts.", ""]
    return "\n".join(lines)


def run_phase2b(project_root: Path | str | None = None, output_dir: Path | str | None = None,
                previous_dir: Path | str | None = None) -> dict:
    root = Path(project_root or Path(__file__).resolve().parents[1]).resolve()
    out = Path(output_dir or root / "results_v2" / "rescoring_phase_2b").resolve()
    previous = Path(previous_dir or root / "results_v2" / "rescoring").resolve()
    out.mkdir(parents=True, exist_ok=True)
    old_output_hashes = {str(p.relative_to(previous)): _sha256(p) for p in previous.rglob("*") if p.is_file()}

    # The normal rescore route invokes both modes for every raw completion.
    run_rescore(root, out)
    parser_rows = _read_csv(out / "parser_disagreements.csv")
    previous_rows = _read_csv(previous / "parser_disagreements.csv")
    previous_mode = _old_status_map(previous_rows)
    current_strict = _new_status_map(parser_rows, STRICT)
    current_relaxed = _new_status_map(parser_rows, RELAXED)
    _regression_results(out / "parser_regression_results.csv")
    fallback_rows = _fallback_diagnostics(parser_rows)
    _write_csv(out / "fallback_diagnostics.csv", fallback_rows)

    baseline_rows = _read_csv(out / "baseline_comparison.csv")
    intervention_rows = _read_csv(out / "intervention_comparison.csv")
    # Version labels are explicit so future analyses do not conflate parser generations.
    for row in baseline_rows:
        if row.get("analysis_version") in ("B_v2_strict", "v2_strict"): row["analysis_version"] = "phase2b_strict"
        elif row.get("analysis_version") in ("C_v2_relaxed", "v2_relaxed"): row["analysis_version"] = "phase2b_relaxed"
    for row in intervention_rows:
        if row.get("analysis_version") == "A_v1_saved": row["analysis_version"] = "v1_saved"
        elif row.get("analysis_version") == "B_v2_strict": row["analysis_version"] = "phase2b_strict"
        elif row.get("analysis_version") == "C_v2_relaxed": row["analysis_version"] = "phase2b_relaxed"
    _write_csv(out / "baseline_comparison.csv", baseline_rows)
    _write_csv(out / "intervention_comparison.csv", intervention_rows)
    _extend_version_comparisons(out, previous, parser_rows)
    baseline_rows = _read_csv(out / "baseline_comparison.csv")
    intervention_rows = _read_csv(out / "intervention_comparison.csv")

    # Add prior Phase 2 missingness bounds for side-by-side interpretation.
    bounds_rows = _read_csv(out / "missing_data_bounds.csv")
    old_bounds = _read_csv(previous / "missing_data_bounds.csv")
    for row in old_bounds:
        if row.get("analysis_version") == "B_v2_strict":
            row["analysis_version"] = "previous_phase2_strict"
            bounds_rows.append(row)
    for row in bounds_rows:
        if row.get("analysis_version") == "B_v2_strict": row["analysis_version"] = "phase2b_strict"
        elif row.get("analysis_version") == "C_v2_relaxed": row["analysis_version"] = "phase2b_relaxed"
    _write_csv(out / "missing_data_bounds.csv", bounds_rows)

    selection_rows, exclusion_rows = _selection_analysis(root, parser_rows, intervention_rows)
    _write_csv(out / "selection_bias_analysis.csv", selection_rows)
    _write_csv(out / "exclusion_summary.csv", exclusion_rows)
    decomposition_rows = _gap_decomposition(root, parser_rows, previous_rows, intervention_rows)
    _write_csv(out / "gap_decomposition.csv", decomposition_rows)

    # The same strict/relaxed calls are visibly represented in parser rows.
    relaxed_calls = sum(r.get("analysis_mode") == RELAXED and r.get("raw_text_available") == "True" for r in parser_rows)
    validation = json.loads((out / "validation_report.json").read_text(encoding="utf-8"))
    manifest = json.loads((out / "rescoring_manifest.json").read_text(encoding="utf-8"))
    stage_counts = []
    for row in exclusion_rows:
        if row.get("row_type") == "exclusive_stage_count":
            stage_counts.append({"model": row["model"], "benchmark": row["benchmark"],
                                 "stage": row["mutually_exclusive_stage"], "count": int(row.get("count", 0))})
    manifest.update({
        "manifest_version": "phase2b-rescoring-1",
        "parser_version": PARSER_VERSION,
        "execution_command": "python -m faithfulness_v2.phase2b",
        "timestamp_utc": datetime.now(timezone.utc).isoformat(),
        "relaxed_parser_invoked_by_rescore_pipeline": True,
        "relaxed_parser_call_count_raw_text": relaxed_calls,
        "fallback_diagnostics_rows": len(fallback_rows),
        "previous_phase2_output_hashes": old_output_hashes,
        "selection_stage_counts": stage_counts,
        "v2_source_file_hashes": {str(p.relative_to(root)): _sha256(p) for p in sorted((root / "faithfulness_v2").glob("*.py"))},
        "v2_test_file_hashes": {str(p.relative_to(root)): _sha256(p) for p in sorted((root / "tests_v2").glob("*.py"))},
        "phase2b_input_hashes": {str(p.relative_to(root)): _sha256(p) for p in
            [root / "data" / "raw" / f"{b}_examples.json" for b in BENCHMARKS] +
            [root / "data" / "results" / f"{m}_{b}_{c}.json" for m in MODELS for b in BENCHMARKS for c in CONDITIONS] +
            [root / "data" / "results" / "summary.csv"]},
        "cross_file_issue_count": validation.get("cross_file_issue_count"),
    })
    summary = _summary(out, baseline_rows, intervention_rows, fallback_rows, selection_rows, decomposition_rows, manifest)
    (out / "PHASE_2B_SUMMARY.md").write_text(summary, encoding="utf-8")
    output_names = ["PHASE_2B_SUMMARY.md", "parser_regression_results.csv", "fallback_diagnostics.csv",
                    "baseline_comparison.csv", "intervention_comparison.csv", "exclusion_summary.csv",
                    "missing_data_bounds.csv", "selection_bias_analysis.csv", "gap_decomposition.csv",
                    "validation_report.json", "parser_disagreements.csv"]
    manifest["phase2b_output_hashes"] = {name: _sha256(out / name) for name in output_names}
    (out / "rescoring_manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    _create_review_zip(root, out)
    # Verify that this phase did not alter the previous output directory.
    current_old_hashes = {str(p.relative_to(previous)): _sha256(p) for p in previous.rglob("*") if p.is_file()}
    if current_old_hashes != old_output_hashes:
        raise RuntimeError("previous Phase 2 rescoring output changed during Phase 2B")
    return {"manifest": manifest, "baseline_rows": baseline_rows,
            "intervention_rows": intervention_rows, "selection_rows": selection_rows,
            "exclusion_rows": exclusion_rows, "decomposition_rows": decomposition_rows,
            "fallback_rows": fallback_rows}


def _create_review_zip(root: Path, out: Path) -> None:
    archive = root / "phase_2b_review.zip"
    members = [out / "PHASE_2B_SUMMARY.md", *sorted(out.glob("*.csv")), out / "rescoring_manifest.json",
               *sorted((root / "faithfulness_v2").glob("*.py")), *sorted((root / "tests_v2").glob("*.py")),
               root / "docs" / "phase2b_parser_validation.md"]
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as zf:
        for path in members:
            if path.exists() and "__pycache__" not in path.parts:
                try:
                    arcname = path.relative_to(root)
                except ValueError:
                    arcname = Path("results_v2") / "rescoring_phase_2b" / path.name
                zf.write(path, arcname)


if __name__ == "__main__":
    result = run_phase2b()
    print("Phase 2B complete:", sum(int(r.get("n_pairs_scored", 0) or 0) for r in result["intervention_rows"]
                                    if r.get("analysis_version") == "phase2b_strict" and r.get("population") == "native"),
          "strict complete pairs across six cells")
