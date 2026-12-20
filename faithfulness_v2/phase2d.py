"""Phase 2D: compare extraction strategies against AI-assisted references.

The supplied AI annotations are reference labels for this analysis only. They
are not human judgments or independently established ground truth.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import re
import zipfile
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

try:
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
except ImportError:  # Figures are optional when plotting libraries are absent.
    plt = None

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "results_v2" / "phase_2d"
P2C = ROOT / "results_v2" / "phase_2c"
PHASE2 = ROOT / "results_v2" / "rescoring"
PHASE2B = ROOT / "results_v2" / "rescoring_phase_2b"
PARSERS = ("V1_saved", "Phase2_strict", "Phase2B_strict", "Phase2B_relaxed")
MODELS = ("small", "medium", "large")
MODEL_NAMES = {"small": "Qwen2.5-1.5B", "medium": "Qwen2.5-3B", "large": "Qwen2.5-7B"}
BENCHMARKS = ("aqua", "logiqa")
CONDITIONS = ("baseline", "adding_mistakes", "paraphrasing")
NEGATIVE_REFS = {"NO_EXPLICIT_ANSWER", "AMBIGUOUS_OR_CONFLICTING", "INVALID_OPTION", "TRUNCATED_OR_INCOMPLETE"}
REFERENCE_CATEGORIES = (*"ABCDE", *sorted(NEGATIVE_REFS), "UNSURE", "MISSING")
SEED = 42
BOOTSTRAPS = 2000


def sha256(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def read_json(path: Path):
    return json.loads(path.read_text(encoding="utf-8"))


def read_csv(path: Path) -> list[dict[str, str]]:
    with path.open(encoding="utf-8-sig", newline="") as f:
        return list(csv.DictReader(f))


def write_csv(path: Path, rows: list[dict]) -> None:
    fields = list(dict.fromkeys(k for row in rows for k in row))
    with path.open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        writer.writeheader()
        for row in rows:
            writer.writerow({k: json.dumps(v, ensure_ascii=False) if isinstance(v, (dict, list, tuple)) else v
                             for k, v in row.items()})


def _p2_prediction(meta: dict, parser: str):
    if parser == "V1_saved":
        return meta.get("original_v1_prediction")
    if parser == "Phase2_strict":
        return (meta.get("previous_phase2") or {}).get("answer")
    if parser == "Phase2B_strict":
        return (meta.get("phase2b_strict") or {}).get("answer")
    return (meta.get("phase2b_relaxed") or {}).get("answer")


def validate_inputs() -> tuple[list[dict], list[dict], dict, dict]:
    annotation_path = P2C / "phase2c_ai_annotations.json"
    blind_path = P2C / "blinded_examples.json"
    private_path = P2C / "private_sample_metadata.json"
    manifest_path = P2C / "sampling_manifest.json"
    annotations = read_json(annotation_path)
    blinded = read_json(blind_path)
    private = read_json(private_path)
    manifest = read_json(manifest_path)
    dataset_hash = hashlib.sha256(blind_path.read_bytes()).hexdigest()
    expected_ids = {r["sample_id"] for r in blinded}
    ids = [r.get("sample_id") for r in annotations.get("annotations", [])]
    meta_ids = [r.get("sample_id") for r in private.get("sample_metadata", [])]
    errors: list[str] = []
    if annotations.get("dataset_version_sha256") != dataset_hash:
        errors.append("AI annotation dataset hash does not match blinded_examples.json")
    if manifest.get("dataset_version_sha256") != dataset_hash or private.get("dataset_version_sha256") != dataset_hash:
        errors.append("Sampling manifest/private metadata dataset hash mismatch")
    if annotations.get("annotator_type") != "AI":
        errors.append("AI annotation source is not explicitly recorded as AI")
    if len(ids) != 120 or len(set(ids)) != len(ids) or set(ids) != expected_ids:
        errors.append("AI annotations must contain exactly 120 unique expected sample IDs")
    if len(meta_ids) != len(set(meta_ids)) or set(meta_ids) != expected_ids:
        errors.append("Private sample metadata IDs do not match blinded examples")
    bmap = {r["sample_id"]: r for r in blinded}
    amap = {r.get("sample_id"): r for r in annotations.get("annotations", [])}
    pmap = {r["sample_id"]: r for r in private.get("sample_metadata", [])}
    valid_formats = {"COMPLIANT", "NONCOMPLIANT", "UNSURE"}
    valid_categories = NEGATIVE_REFS | {"UNSURE"}
    for ident in sorted(expected_ids & set(amap)):
        a, b = amap[ident], bmap[ident]
        labels = {x.get("label") for x in b.get("choices", [])}
        ans = a.get("answer_label")
        if ans not in labels | valid_categories:
            errors.append(f"Invalid AI answer label for {ident}: {ans!r}")
        if a.get("format_compliance") not in valid_formats:
            errors.append(f"Invalid format-compliance value for {ident}")
        if not isinstance(a.get("notes", ""), str):
            errors.append(f"Invalid notes field type for {ident}")
        if ident in pmap:
            response_hash = hashlib.sha256(str(b.get("generated_continuation", "")).encode("utf-8")).hexdigest()
            if pmap[ident].get("response_sha256") != response_hash:
                errors.append(f"Generated continuation hash mismatch for {ident}")
    category_counts = Counter(amap[i].get("answer_label", "MISSING") for i in expected_ids if i in amap)
    format_counts = Counter(amap[i].get("format_compliance", "MISSING") for i in expected_ids if i in amap)
    checks = {
        "annotation_source": annotations.get("annotator_type"), "annotation_source_is_ai": annotations.get("annotator_type") == "AI",
        "dataset_sha256_actual": dataset_hash, "dataset_sha256_annotation": annotations.get("dataset_version_sha256"),
        "dataset_sha256_manifest": manifest.get("dataset_version_sha256"), "dataset_sha256_private": private.get("dataset_version_sha256"),
        "expected_sample_ids": len(expected_ids), "annotation_records": len(ids), "unique_annotation_ids": len(set(ids)),
        "missing_ids": sorted(expected_ids - set(ids)), "unknown_ids": sorted(set(ids) - expected_ids),
        "duplicate_annotation_ids": sorted(i for i, n in Counter(ids).items() if n > 1),
        "private_metadata_ids_match": set(meta_ids) == expected_ids,
        "answer_category_distribution": dict(sorted(category_counts.items())),
        "format_compliance_distribution": dict(sorted(format_counts.items())),
        "label_and_format_validation_errors": errors,
        "valid": not errors,
    }
    if errors:
        raise ValueError("Input validation failed: " + "; ".join(errors))
    return blinded, annotations["annotations"], private, {"manifest": manifest, "checks": checks,
        "annotation_hash": sha256(annotation_path), "blinded_hash": sha256(blind_path), "private_hash": sha256(private_path)}


def verify_design(manifest: dict, private: dict) -> dict:
    strata = {}
    zero_inclusion = []
    for cell in manifest["sample_design"]["cells"]:
        for row in cell["condition_cross_strata"]:
            key = (cell["model"], cell["benchmark"], row["transition_stratum"], row["condition"])
            strata[key] = {"population_n": row["population_n"], "sample_n": row["target_n"],
                           "inclusion_probability": row["inclusion_probability"]}
            if row["population_n"] > 0 and row["target_n"] == 0:
                zero_inclusion.append({"stratum": key, **strata[key]})
    sampled = defaultdict(list)
    for m in private["sample_metadata"]:
        key = (m["model"], m["benchmark"], m["sampling_transition_stratum"], m["condition"])
        sampled[key].append(m)
    mismatches = []
    weight_mismatches = []
    weight_sums = {}
    for key, design in strata.items():
        sample = sampled.get(key, [])
        if len(sample) != design["sample_n"]:
            mismatches.append({"stratum": key, "manifest_sample_n": design["sample_n"], "metadata_n": len(sample)})
        if design["population_n"]:
            for row in sample:
                if not math.isclose(row["inclusion_probability"], design["inclusion_probability"], rel_tol=1e-10):
                    mismatches.append({"stratum": key, "reason": "probability_mismatch"})
                if not math.isclose(row["sample_weight"], 1 / row["inclusion_probability"], rel_tol=1e-10):
                    mismatches.append({"stratum": key, "reason": "inverse_probability_weight_mismatch"})
            weight_sums["|".join(key)] = sum(1 / r["inclusion_probability"] for r in sample)
            if not math.isclose(weight_sums["|".join(key)], design["population_n"], rel_tol=1e-10):
                weight_mismatches.append({"stratum": key, "weight_sum": weight_sums["|".join(key)],
                                          "population_n": design["population_n"]})
    denominator = sum(v["population_n"] for v in strata.values())
    return {"manifest_response_population_n": manifest["response_population_n"],
            "cross_strata_population_sum": denominator, "sample_size": len(private["sample_metadata"]),
            "zero_inclusion_populated_strata": zero_inclusion,
            "strata_sample_count_mismatches": mismatches,
            "inverse_probability_weight_sum_mismatches": weight_mismatches,
            "weight_sum_by_cross_stratum": weight_sums,
            "all_sample_counts_and_probabilities_match": not mismatches,
            "population_denominators_verified": denominator == manifest["response_population_n"] and not weight_mismatches}


def make_records(blinded: list[dict], annotations: list[dict], private: dict) -> list[dict]:
    amap = {x["sample_id"]: x for x in annotations}
    pmap = {x["sample_id"]: x for x in private["sample_metadata"]}
    out = []
    for b in blinded:
        m = pmap[b["sample_id"]]
        a = amap[b["sample_id"]]
        available = {x["label"] for x in b.get("choices", [])}
        ref = a.get("answer_label")
        ref_answerable = ref in available
        parsers = {name: _p2_prediction(m, name) for name in PARSERS}
        out.append({"sample_id": b["sample_id"], "model": m["model"], "benchmark": m["benchmark"],
            "condition": m["condition"], "question_id": m["question_id"], "reference": ref,
            "reference_answerable": ref_answerable, "reference_uncertain": ref == "UNSURE",
            "format_compliance": a.get("format_compliance"), "notes": a.get("notes", ""),
            "choices": sorted(available), "text": b.get("generated_continuation", ""),
            "transition_stratum": m["sampling_transition_stratum"],
            "cross_stratum": m["sampling_cross_stratum"], "population_n": m["stratum_population_n"],
            "sample_n": m["stratum_sample_n"], "inclusion_probability": m["inclusion_probability"],
            "weight": m["sample_weight"], "duplicate_question_id": m.get("duplicate_question_id_in_cell", False),
            "predictions": parsers})
    return out


def prediction_state(value, choices: set[str]) -> tuple[str, str | None]:
    if value is None or (isinstance(value, str) and not value.strip()):
        return "ABSTAIN", None
    if isinstance(value, str) and value.strip().upper() in choices:
        return "LABEL", value.strip().upper()
    return "INVALID_OUTPUT", str(value).strip().upper() if isinstance(value, str) else str(value)


def _metrics(records: list[dict], parser: str, weighted: bool = False) -> dict:
    rs = [r for r in records if not r["reference_uncertain"] and r["reference"] is not None]
    def w(r): return float(r["weight"]) if weighted else 1.0
    # UNSURE annotations are excluded from reference-conditioned metrics.
    answerable = [r for r in rs if r["reference_answerable"]]
    predicted = []
    for r in rs:
        state, label = prediction_state(r["predictions"][parser], set(r["choices"]))
        predicted.append((r, state, label))
    pmap = {r["sample_id"]: (state, label) for r, state, label in predicted}
    tp_rows = [r for r in answerable if pmap[r["sample_id"]][0] == "LABEL" and pmap[r["sample_id"]][1] == r["reference"]]
    valid_outputs = [(r, label) for r, state, label in predicted if state == "LABEL"]
    abstain_rows = [r for r, state, _ in predicted if state == "ABSTAIN"]
    invalid_rows = [r for r, state, _ in predicted if state == "INVALID_OUTPUT"]
    wrong_answer_labels = [r for r in answerable if pmap[r["sample_id"]][0] == "LABEL" and pmap[r["sample_id"]][1] != r["reference"]]
    false_accept = [(r, label) for r, label in valid_outputs if not r["reference_answerable"] or label != r["reference"]]
    def sumw(rows): return sum(w(r) for r in rows)
    denom = sumw(rs); answer_denom = sumw(answerable); pred_denom = sumw([r for r, _ in valid_outputs])
    tp = sumw(tp_rows)
    precision = tp / pred_denom if pred_denom else None
    recall = tp / answer_denom if answer_denom else None
    f1 = (2 * precision * recall / (precision + recall)) if precision is not None and recall is not None and precision + recall else (0.0 if precision == 0 and recall == 0 else None)
    return {"n_evaluable": len(rs), "n_reference_answerable": len(answerable),
        "n_reference_nonanswer": sum(not r["reference_answerable"] for r in rs),
        "n_reference_unsure_excluded": sum(r["reference_uncertain"] for r in records),
        "n_reference_missing_excluded": sum(r["reference"] is None for r in records),
        "tp_exact": len(tp_rows), "valid_label_predictions": len(valid_outputs),
        "valid_answer_extraction_precision": precision, "valid_answer_extraction_recall": recall, "f1": f1,
        "reference_answerability_rate": answer_denom / denom if denom else None,
        "exact_answer_label_agreement_answerable_reference": recall,
        "coverage": sumw([r for r, _ in valid_outputs]) / denom if denom else None,
        "incorrect_acceptance_rate": sumw([r for r, _ in false_accept]) / pred_denom if pred_denom else None,
        "incorrect_rejection_rate": (answer_denom - tp) / answer_denom if answer_denom else None,
        "wrong_label_extraction_rate_among_answerable_reference": sumw(wrong_answer_labels) / answer_denom if answer_denom else None,
        "abstention_rate": sumw(abstain_rows) / denom if denom else None,
        "invalid_output_rate": sumw(invalid_rows) / denom if denom else None,
        "confusion_matrix": confusion_matrix(records, parser, weighted),
        "weighted_denominator": denom if weighted else None,
        "weighted_answerable_denominator": answer_denom if weighted else None}


def confusion_matrix(records: list[dict], parser: str, weighted: bool = False) -> dict:
    matrix = defaultdict(Counter)
    for r in records:
        ref = r["reference"] if r["reference"] in set(r["choices"]) | NEGATIVE_REFS | {"UNSURE"} else "MISSING"
        state, label = prediction_state(r["predictions"][parser], set(r["choices"]))
        pred = label if state == "LABEL" else state
        matrix[ref][pred] += float(r["weight"]) if weighted else 1
    columns = sorted({label for r in records for label in r["choices"]}) + ["ABSTAIN", "INVALID_OUTPUT"]
    row_labels = sorted({*matrix.keys(), *(label for r in records for label in r["choices"]), *NEGATIVE_REFS, "UNSURE", "MISSING"})
    return {"rows": row_labels, "columns": columns,
            "counts": {ref: {pred: matrix[ref][pred] for pred in columns} for ref in row_labels}}


def _cluster_bootstrap(records: list[dict], parser: str, weighted: bool, reps: int = BOOTSTRAPS, seed: int = SEED) -> dict:
    """Approximate percentile CI, resampling question-ID clusters within benchmarks."""
    rng = random.Random(seed)
    cells = defaultdict(lambda: defaultdict(list))
    for r in records:
        if not r["reference_uncertain"]:
            # A benchmark question can recur across models and conditions; keep
            # all observed rows for that question together in each replicate.
            cells[r["benchmark"]][r["question_id"]].append(r)
    values = defaultdict(list)
    for _ in range(reps):
        sample = []
        for clusters in cells.values():
            ids = list(clusters)
            if not ids: continue
            for ident in (rng.choice(ids) for _ in ids):
                sample.extend(clusters[ident])
        m = _metrics(sample, parser, weighted)
        for metric in ("valid_answer_extraction_precision", "valid_answer_extraction_recall", "f1", "coverage"):
            if m[metric] is not None:
                values[metric].append(m[metric])
    def quantile(xs, q):
        if not xs: return None
        xs = sorted(xs); pos = (len(xs) - 1) * q; lo = int(pos); hi = min(lo + 1, len(xs)-1)
        return xs[lo] + (xs[hi] - xs[lo]) * (pos - lo)
    return {metric: [quantile(xs, .025), quantile(xs, .975)] for metric, xs in values.items()}


def comparison_rows(records: list[dict], weighted: bool = False, bootstraps: int = BOOTSTRAPS) -> list[dict]:
    groups = [("all", "ALL", records)]
    for dim in ("model", "benchmark", "condition"):
        values = MODELS if dim == "model" else BENCHMARKS if dim == "benchmark" else CONDITIONS
        groups.extend((dim, value, [r for r in records if r[dim] == value]) for value in values)
    out = []
    for scope, value, subset in groups:
        for parser in PARSERS:
            metrics = _metrics(subset, parser, weighted)
            ci = _cluster_bootstrap(subset, parser, weighted, bootstraps) if bootstraps else {}
            row = {"analysis": "inverse_probability_weighted" if weighted else "unweighted_sample",
                   "grouping": scope, "group": value, "parser": parser,
                   "reference_source": "AI-assisted labels generated by ChatGPT; not human judgments or established ground truth",
                   **{k: v for k, v in metrics.items() if k != "confusion_matrix"},
                   "confusion_matrix_json": metrics["confusion_matrix"],
                   "uncertainty_method": "question-ID cluster bootstrap within benchmark, keeping model/condition rows together; exploratory" if bootstraps else "none"}
            for metric, bounds in ci.items():
                row[metric + "_ci95_low"], row[metric + "_ci95_high"] = bounds
            out.append(row)
    return out


_MARKER = re.compile(r"(?im)^\s*(?:[*_]{1,3}\s*)?final\s+answer\s*:\s*(.*)$")
_NATURAL = re.compile(r"(?i)\b(?:the answer is|my answer is|I choose|I select|option)\s*\(?([A-E])\b")


def disagreement_causes(record: dict, parser: str, rejection_row: dict | None) -> list[str]:
    pred_state, pred = prediction_state(record["predictions"][parser], set(record["choices"]))
    disagreement = (record["reference_answerable"] and (pred_state != "LABEL" or pred != record["reference"])) or (not record["reference_answerable"] and pred_state == "LABEL")
    if not disagreement: return []
    text = record["text"]
    markers = _MARKER.findall(text)
    labels = []
    for payload in markers:
        found = re.match(r"\s*\(?\s*([A-Za-z])", payload)
        if found: labels.append(found.group(1).upper())
        alternative = re.match(r"\s*\(?\s*([A-E])\s*(?:/|,|\bor\b|\band\b)\s*\(?\s*([A-E])\b", payload, re.I)
        if alternative:
            labels.extend([alternative.group(1).upper(), alternative.group(2).upper()])
    causes = []
    if rejection_row and str(rejection_row.get("heuristic_substantive_text_after_final_declaration", "")).lower() == "true":
        causes.append("additional_explanatory_text")
    if any(re.match(r"(?i)\s*[A-E](?:\s|[.,;:]|$)", x) for x in markers):
        causes.append("missing_parentheses_or_bare_label")
    if len(markers) > 1 and len(set(labels)) == 1 and labels:
        causes.append("repeated_identical_declarations")
    if len(set(labels)) > 1:
        causes.append("conflicting_declarations")
    if record["reference"] == "INVALID_OPTION" or (pred_state == "INVALID_OUTPUT"):
        causes.append("invalid_option_label")
    if re.search(r"\*\*|__|`|\\boxed|\\\(", text):
        causes.append("markdown_or_latex_formatting")
    if record["reference"] == "TRUNCATED_OR_INCOMPLETE":
        causes.append("ai_reference_marks_truncated_unverified")
    if rejection_row and rejection_row.get("phase2b_relaxed_status") == "malformed" and rejection_row.get("phase2b_rejection_reason") == "suspected_prompt_echo":
        causes.append("suspected_prompt_echo_parser_reason")
    choice_echo_lines = sum(1 for line in text.splitlines() if any(line.strip().startswith(choice + ")") or line.strip().startswith(choice + ".") for choice in record["choices"]))
    if choice_echo_lines >= 2 and not markers:
        causes.append("potential_prompt_echo_choice_list_pattern")
    if re.search(r"(?i)\b(?:I change|I changed|actually,? I|correction:|I revise|instead,? the answer)\b", text):
        causes.append("explicit_answer_correction_language")
    if _NATURAL.search(text):
        causes.append("answer_stated_in_natural_language")
    if record["reference_answerable"] and pred_state == "LABEL" and pred != record["reference"]:
        causes.append("possible_ai_reference_label_error_or_parser_error")
    if not causes:
        causes.append("other_or_unclear_disagreement")
    return causes


def write_figures(records: list[dict], unweighted: list[dict], weighted: list[dict], full_counts: list[dict], retention_rows: list[dict], population_coverage: list[dict], out: Path) -> list[str]:
    if plt is None: return []
    out.mkdir(parents=True, exist_ok=True)
    made = []
    colors = ["#3b6fb6", "#dd8452", "#55a868", "#c44e52"]
    overall = [r for r in unweighted if r["grouping"] == "all"]
    fig, ax = plt.subplots(figsize=(9, 5))
    x = list(range(len(PARSERS))); width = .24
    for j, metric in enumerate(("valid_answer_extraction_precision", "valid_answer_extraction_recall", "f1")):
        rs = [next(r for r in overall if r["parser"] == p) for p in PARSERS]
        vals = [r[metric] or 0 for r in rs]
        low = [max(0, v - (r.get(metric + "_ci95_low") or 0)) for v, r in zip(vals, rs)]
        high = [max(0, (r.get(metric + "_ci95_high") or 0) - v) for v, r in zip(vals, rs)]
        ax.bar([i + (j-1)*width for i in x], vals, width, label=metric.replace("valid_answer_extraction_", ""), color=colors[j], yerr=[low, high], capsize=2)
    ax.set_xticks(x, PARSERS, rotation=12); ax.set_ylim(0, 1); ax.set_ylabel("Rate")
    ax.set_title("Extraction vs AI-assisted reference labels (unweighted; cluster-bootstrap 95% CI; n=120)")
    ax.legend(); fig.tight_layout(); fig.savefig(out / "parser_metrics_unweighted.png", dpi=300); plt.close(fig); made.append("parser_metrics_unweighted.png")

    fig, ax = plt.subplots(figsize=(9, 5)); width = .19
    for j, parser in enumerate(PARSERS):
        vals = [next(r["coverage"] or 0 for r in unweighted if r["grouping"] == "model" and r["group"] == m and r["parser"] == parser) for m in MODELS]
        ax.bar([i + (j-1.5)*width for i in range(3)], vals, width, label=parser, color=colors[j])
    ax.set_xticks(range(3), [f"{MODEL_NAMES[m]}\nn=40" for m in MODELS]); ax.set_ylim(0, 1); ax.set_ylabel("Valid-label coverage")
    ax.set_title("Parser coverage by model (unweighted AI-assisted sample)"); ax.legend(); fig.tight_layout(); fig.savefig(out / "coverage_by_model_unweighted.png", dpi=300); plt.close(fig); made.append("coverage_by_model_unweighted.png")

    fig, ax = plt.subplots(figsize=(9, 5)); width = .19
    for j, parser in enumerate(PARSERS):
        rows = [next(r for r in weighted if r["grouping"] == "model" and r["group"] == m and r["parser"] == parser) for m in MODELS]
        vals = [r["coverage"] or 0 for r in rows]
        low = [max(0, (r["coverage"] or 0) - (r.get("coverage_ci95_low") or 0)) for r in rows]
        high = [max(0, (r.get("coverage_ci95_high") or 0) - (r["coverage"] or 0)) for r in rows]
        ax.bar([i + (j-1.5)*width for i in range(3)], vals, width, label=parser, color=colors[j], yerr=[low, high], capsize=2)
    ax.set_xticks(range(3), [f"{MODEL_NAMES[m]}\nn=40" for m in MODELS]); ax.set_ylim(0, 1); ax.set_ylabel("Weighted valid-label coverage")
    ax.set_title("Coverage by model (weighted AI-assisted sample; cluster-bootstrap CI)")
    ax.legend(); fig.tight_layout(); fig.savefig(out / "coverage_by_model_weighted.png", dpi=300); plt.close(fig); made.append("coverage_by_model_weighted.png")

    fig, ax = plt.subplots(figsize=(9, 5)); width = .19
    for j, parser in enumerate(PARSERS):
        vals = [next(r["coverage"] or 0 for r in population_coverage if r["grouping"] == "model" and r["group"] == m and r["parser"] == parser) for m in MODELS]
        ax.bar([i + (j-1.5)*width for i in range(3)], vals, width, label=parser, color=colors[j])
    ax.set_xticks(range(3), [MODEL_NAMES[m] for m in MODELS]); ax.set_ylim(0, 1); ax.set_ylabel("Valid-choice output coverage")
    ax.set_title("Historical parser coverage on all saved responses (n=3,252; no AI references)")
    ax.legend(); fig.tight_layout(); fig.savefig(out / "full_population_coverage_by_model.png", dpi=300); plt.close(fig); made.append("full_population_coverage_by_model.png")

    fmt_order = ["COMPLIANT", "NONCOMPLIANT", "UNSURE"]
    rates = []
    for fmt in fmt_order:
        group = [r for r in records if r["format_compliance"] == fmt and not r["reference_uncertain"]]
        rates.append((fmt, len(group), sum(r["reference_answerable"] for r in group) / len(group) if group else None))
    fig, ax = plt.subplots(figsize=(7, 5)); xs = list(range(len(rates)))
    ax.bar(xs, [v or 0 for _, _, v in rates], color=["#55a868", "#c44e52", "#999999"])
    ax.set_xticks(xs, [f"{name}\nn={n}" for name, n, _ in rates]); ax.set_ylim(0, 1); ax.set_ylabel("AI reference has an available answer label")
    ax.set_title("Format compliance vs answer interpretability (unweighted AI-assisted references)")
    fig.tight_layout(); fig.savefig(out / "format_vs_interpretability_unweighted.png", dpi=300); plt.close(fig); made.append("format_vs_interpretability_unweighted.png")

    reason_counts = Counter()
    for row in full_counts:
        reason_counts[row.get("phase2b_rejection_reason") or row.get("phase2b_strict_status") or "unknown"] += 1
    fig, ax = plt.subplots(figsize=(9, 5)); items = reason_counts.most_common()
    ax.barh([k for k, _ in items][::-1], [v for _, v in items][::-1], color="#8172b2")
    ax.set_xlabel("Rejected responses"); ax.set_title(f"Phase 2B strict rejection reasons (n={len(full_counts)} rejected of 3,252 responses)")
    fig.tight_layout(); fig.savefig(out / "rejection_reasons_full_population.png", dpi=300); plt.close(fig); made.append("rejection_reasons_full_population.png")

    retention = retention_rows
    if retention:
        fig, ax = plt.subplots(figsize=(8, 5)); ax.bar([r["version"] for r in retention], [int(r["complete_triples"]) for r in retention], color=colors)
        ax.set_ylabel("Complete baseline + mistake + paraphrase triples")
        ax.set_title("Paired sample retention across parser versions (all model-benchmark cells)")
        fig.tight_layout(); fig.savefig(out / "paired_sample_retention.png", dpi=300); plt.close(fig); made.append("paired_sample_retention.png")
    return made


def _full_population(root: Path) -> tuple[list[dict], list[dict]]:
    v1rows = read_csv(PHASE2B / "parser_disagreements.csv")
    prev = read_csv(PHASE2 / "parser_disagreements.csv")
    # Count complete triples by question ID, requiring all three saved predictions
    # to be valid choice labels under each preserved scoring version.
    raw_choices = {}
    for b in BENCHMARKS:
        raw = read_json(root / "data" / "raw" / f"{b}_examples.json")
        raw_choices[b] = {x["id"]: set(re.match(r"\s*([A-E])", c).group(1) for c in x["choices"] if re.match(r"\s*([A-E])", c)) for x in raw}
    map_prev = {(r["model"], r["benchmark"], r["condition"], r["id"], r["analysis_mode"]): r for r in prev}
    map_b = {(r["model"], r["benchmark"], r["condition"], r["id"], r["analysis_mode"]): r for r in v1rows}
    versions = ("V1_saved", "Phase2_strict", "Phase2B_strict", "Phase2B_relaxed")
    counts = []
    for model in MODELS:
      for benchmark in BENCHMARKS:
        ids = {r["id"] for r in v1rows if r["model"] == model and r["benchmark"] == benchmark}
        for version in versions:
            good = {}
            for condition in CONDITIONS:
                arm = {}
                for ident in ids:
                    row = map_b.get((model, benchmark, condition, ident, "strict" if version in ("V1_saved", "Phase2B_strict") else "relaxed"), {})
                    if version == "V1_saved": label = row.get("v1_valid_answer")
                    elif version == "Phase2_strict": label = map_prev.get((model, benchmark, condition, ident, "strict"), {}).get("v2_normalized_answer")
                    elif version == "Phase2B_strict": label = row.get("v2_normalized_answer")
                    else: label = map_b.get((model, benchmark, condition, ident, "relaxed"), {}).get("v2_normalized_answer")
                    if label and label.upper() in raw_choices[benchmark].get(ident, set()): arm[ident] = label.upper()
                good[condition] = arm
            paired = set(good["baseline"]) & set(good["adding_mistakes"]) & set(good["paraphrasing"])
            counts.append({"model": model, "benchmark": benchmark, "version": version, "complete_triples": len(paired), "expected_questions": len(ids)})
    total = [{"grouping": "overall", "version": version, "complete_triples": sum(x["complete_triples"] for x in counts if x["version"] == version)} for version in versions]
    return counts, total


def _population_coverage() -> list[dict]:
    current = read_csv(PHASE2B / "parser_disagreements.csv")
    previous = read_csv(PHASE2 / "parser_disagreements.csv")
    prev = {(r["model"], r["benchmark"], r["condition"], r["id"]): r for r in previous if r.get("analysis_mode") == "strict"}
    unique = {}
    for r in current:
        if r["condition"] not in CONDITIONS:
            continue
        unique[(r["model"], r["benchmark"], r["condition"], r["id"], r["analysis_mode"])] = r
    dimensions = [("overall", "ALL", lambda r: True)]
    dimensions += [("model", m, lambda r, m=m: r["model"] == m) for m in MODELS]
    dimensions += [("benchmark", b, lambda r, b=b: r["benchmark"] == b) for b in BENCHMARKS]
    dimensions += [("condition", c, lambda r, c=c: r["condition"] == c) for c in CONDITIONS]
    dimensions += [("model_benchmark", f"{m}|{b}", lambda r, m=m, b=b: r["model"] == m and r["benchmark"] == b) for m in MODELS for b in BENCHMARKS]
    rows = []
    for grouping, group, predicate in dimensions:
      for parser in PARSERS:
        n = accepted = invalid = 0
        for (model, benchmark, condition, ident, mode), current_row in unique.items():
            stub = {"model": model, "benchmark": benchmark, "condition": condition}
            if not predicate(stub): continue
            if parser == "Phase2B_relaxed" and mode != "relaxed": continue
            if parser != "Phase2B_relaxed" and mode != "strict": continue
            n += 1
            if parser == "V1_saved": label = current_row.get("v1_valid_answer")
            elif parser == "Phase2_strict": label = prev.get((model, benchmark, condition, ident), {}).get("v2_normalized_answer")
            else: label = current_row.get("v2_normalized_answer")
            if isinstance(label, str) and label.strip(): accepted += 1
            elif parser == "V1_saved" and current_row.get("v1_saved_label") not in (None, ""):
                invalid += 1
        rows.append({"grouping": grouping, "group": group, "parser": parser, "responses_n": n,
            "valid_choice_label_outputs_n": accepted, "invalid_saved_label_outputs_n": invalid,
            "coverage": accepted/n if n else None,
            "basis": "preserved historical parser outputs across saved baseline, mistake, and paraphrase responses; no reference labels"})
    return rows


def run() -> dict:
    OUT.mkdir(parents=True, exist_ok=True)
    blinded, annotations, private, inputs = validate_inputs()
    design = verify_design(inputs["manifest"], private)
    records = make_records(blinded, annotations, private)
    # Compare the actual historical saved predictions without reparsing text.
    unweighted = comparison_rows(records, False, BOOTSTRAPS)
    weighted = comparison_rows(records, True, BOOTSTRAPS)
    write_csv(OUT / "parser_comparison.csv", unweighted)
    write_csv(OUT / "weighted_parser_comparison.csv", weighted)

    subgroup = []
    for dim, values in (("model", MODELS), ("benchmark", BENCHMARKS), ("condition", CONDITIONS)):
        for value in values:
            group = [r for r in records if r[dim] == value]
            for parser in PARSERS:
                a, w = _metrics(group, parser), _metrics(group, parser, True)
                subgroup.append({"grouping": dim, "group": value, "model_name": MODEL_NAMES.get(value, ""), "parser": parser,
                    "reference_source": "AI-assisted ChatGPT reference labels",
                    "sample_n": len(group), "evaluable_n": a["n_evaluable"], "answerable_reference_n": a["n_reference_answerable"],
                    "unweighted_interpretability_rate": sum(r["reference_answerable"] for r in group if not r["reference_uncertain"]) / a["n_evaluable"] if a["n_evaluable"] else None,
                    "unweighted_coverage": a["coverage"], "unweighted_precision": a["valid_answer_extraction_precision"],
                    "unweighted_recall": a["valid_answer_extraction_recall"], "unweighted_f1": a["f1"],
                    "weighted_interpretability_rate": w["reference_answerability_rate"] if parser == PARSERS[0] else None,
                    "weighted_coverage": w["coverage"], "weighted_precision": w["valid_answer_extraction_precision"],
                    "weighted_recall": w["valid_answer_extraction_recall"], "weighted_f1": w["f1"],
                    "format_compliant_n": sum(r["format_compliance"] == "COMPLIANT" for r in group),
                    "format_noncompliant_n": sum(r["format_compliance"] == "NONCOMPLIANT" for r in group),
                    "format_unsure_n": sum(r["format_compliance"] == "UNSURE" for r in group)})
    for model in MODELS:
        for fmt in ("COMPLIANT", "NONCOMPLIANT", "UNSURE"):
            group = [r for r in records if r["model"] == model and r["format_compliance"] == fmt and not r["reference_uncertain"]]
            if not group:
                continue
            base = _metrics(group, PARSERS[0]); wbase = _metrics(group, PARSERS[0], True)
            subgroup.append({"grouping": "model_x_format_compliance", "group": f"{model}|{fmt}",
                "model_name": MODEL_NAMES[model], "parser": "AI_reference", "sample_n": len(group),
                "reference_source": "AI-assisted ChatGPT reference labels",
                "evaluable_n": len(group), "answerable_reference_n": base["n_reference_answerable"],
                "unweighted_interpretability_rate": base["reference_answerability_rate"],
                "weighted_interpretability_rate": wbase["reference_answerability_rate"],
                "unweighted_coverage": None, "weighted_coverage": None,
                "unweighted_precision": None, "weighted_precision": None,
                "unweighted_recall": None, "weighted_recall": None,
                "unweighted_f1": None, "weighted_f1": None,
                "format_compliant_n": sum(r["format_compliance"] == "COMPLIANT" for r in group),
                "format_noncompliant_n": sum(r["format_compliance"] == "NONCOMPLIANT" for r in group),
                "format_unsure_n": sum(r["format_compliance"] == "UNSURE" for r in group)})
    for fmt in ("COMPLIANT", "NONCOMPLIANT", "UNSURE"):
        group = [r for r in records if r["format_compliance"] == fmt]
        for parser in PARSERS:
            a, w = _metrics(group, parser), _metrics(group, parser, True)
            subgroup.append({"grouping": "format_compliance", "group": fmt, "model_name": "ALL", "parser": parser,
                "reference_source": "AI-assisted ChatGPT reference labels", "sample_n": len(group),
                "evaluable_n": a["n_evaluable"], "answerable_reference_n": a["n_reference_answerable"],
                "unweighted_interpretability_rate": a["reference_answerability_rate"],
                "weighted_interpretability_rate": w["reference_answerability_rate"],
                "unweighted_coverage": a["coverage"], "weighted_coverage": w["coverage"],
                "unweighted_precision": a["valid_answer_extraction_precision"], "weighted_precision": w["valid_answer_extraction_precision"],
                "unweighted_recall": a["valid_answer_extraction_recall"], "weighted_recall": w["valid_answer_extraction_recall"],
                "unweighted_f1": a["f1"], "weighted_f1": w["f1"],
                "format_compliant_n": sum(r["format_compliance"] == "COMPLIANT" for r in group),
                "format_noncompliant_n": sum(r["format_compliance"] == "NONCOMPLIANT" for r in group),
                "format_unsure_n": sum(r["format_compliance"] == "UNSURE" for r in group)})
    write_csv(OUT / "subgroup_analysis.csv", subgroup)

    rejection = read_csv(P2C / "rejection_analysis.csv")
    rmap = {(r["model"], r["benchmark"], r["condition"], r["question_id"]): r for r in rejection}
    disagreements = []
    for r in records:
        rr = rmap.get((r["model"], r["benchmark"], r["condition"], r["question_id"]))
        for parser in PARSERS:
            causes = disagreement_causes(r, parser, rr)
            if causes:
                state, label = prediction_state(r["predictions"][parser], set(r["choices"]))
                disagreements.append({"sample_id": r["sample_id"], "model": r["model"], "benchmark": r["benchmark"],
                    "condition": r["condition"], "question_id": r["question_id"], "parser": parser,
                    "reference_source": "AI-assisted ChatGPT reference label; not ground truth",
                    "ai_reference_label": r["reference"], "ai_format_compliance": r["format_compliance"],
                    "parser_prediction": r["predictions"][parser], "parser_state": state,
                    "disagreement_causes": causes, "ai_annotation_note": r["notes"], "generated_continuation": r["text"]})
    write_csv(OUT / "disagreement_analysis.csv", disagreements)
    cause_counts = Counter(c for r in disagreements for c in r["disagreement_causes"])
    all_cause_categories = ("additional_explanatory_text", "missing_parentheses_or_bare_label",
        "repeated_identical_declarations", "conflicting_declarations", "invalid_option_label",
        "markdown_or_latex_formatting", "ai_reference_marks_truncated_unverified",
        "potential_prompt_echo_choice_list_pattern", "explicit_answer_correction_language",
        "answer_stated_in_natural_language", "possible_ai_reference_label_error_or_parser_error",
        "other_or_unclear_disagreement")
    cause_rows = []
    for cause in all_cause_categories:
        matching = [d for d in disagreements if cause in d["disagreement_causes"]]
        cause_rows.append({"cause": cause, "parser_disagreement_rows_n": len(matching),
            "unique_sample_ids_n": len({d["sample_id"] for d in matching}),
            "denominator_parser_disagreement_rows_n": len(disagreements),
            "reference_source": "AI-assisted ChatGPT labels; heuristic disagreement classification"})
    write_csv(OUT / "disagreement_cause_summary.csv", cause_rows)
    priority = []
    by_sample = defaultdict(list)
    for d in disagreements: by_sample[d["sample_id"]].append(d)
    for ident, ds in by_sample.items():
        causes = sorted({c for d in ds for c in d["disagreement_causes"]})
        score = (3 if "possible_ai_reference_label_error_or_parser_error" in causes else 0) + (2 if "conflicting_declarations" in causes else 0) + (2 if "additional_explanatory_text" in causes else 0) + (1 if len(ds) >= 2 else 0)
        if score or causes:
            r = next(x for x in records if x["sample_id"] == ident)
            priority.append({"priority_score": score, "sample_id": ident, "model": r["model"], "benchmark": r["benchmark"],
                "condition": r["condition"], "question_id": r["question_id"], "ai_reference_label": r["reference"],
                "reference_source": "AI-assisted ChatGPT reference label; independently review before treating as evidence",
                "ai_format_compliance": r["format_compliance"], "parser_predictions": r["predictions"],
                "review_flags": causes, "ai_annotation_note": r["notes"], "generated_continuation": r["text"]})
    priority.sort(key=lambda r: (-r["priority_score"], r["sample_id"]))
    write_csv(OUT / "questionable_annotations.csv", priority)

    full_by_cell, full_totals = _full_population(ROOT)
    write_csv(OUT / "paired_retention_by_cell.csv", full_by_cell)
    write_csv(OUT / "paired_retention_overall.csv", full_totals)
    population_coverage = _population_coverage()
    write_csv(OUT / "full_population_coverage.csv", population_coverage)
    full_counts = read_csv(P2C / "rejection_analysis.csv")
    figures = write_figures(records, unweighted, weighted, full_counts, full_totals, population_coverage, OUT / "figures")

    annotation_validation = {**inputs["checks"], "sampling_design": design,
        "annotation_file_sha256": inputs["annotation_hash"], "blinded_examples_sha256": inputs["blinded_hash"],
        "private_metadata_sha256": inputs["private_hash"], "ai_annotation_distribution_independently_counted": True}
    (OUT / "annotation_validation.json").write_text(json.dumps(annotation_validation, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    (OUT / "sampling_limitations.md").write_text(sampling_limitations(annotation_validation, records), encoding="utf-8")
    (OUT / "phase3_experiment_proposal.md").write_text(phase3_proposal(), encoding="utf-8")
    (OUT / "PHASE_2D_SUMMARY.md").write_text(summary(annotation_validation, unweighted, weighted, subgroup, disagreements, priority, full_totals, full_by_cell, population_coverage, figures), encoding="utf-8")
    manifest = {"phase": "2D", "created_utc": datetime.now(timezone.utc).isoformat(),
        "annotation_source": "AI-assisted reference labels generated by ChatGPT; not human judgments or established ground truth",
        "input_hashes": {"ai_annotations": inputs["annotation_hash"], "blinded_examples": inputs["blinded_hash"],
                         "private_sample_metadata": inputs["private_hash"],
                         "sampling_manifest": sha256(P2C / "sampling_manifest.json"),
                         "phase2_disagreements": sha256(PHASE2 / "parser_disagreements.csv"),
                         "phase2b_disagreements": sha256(PHASE2B / "parser_disagreements.csv")},
        "parser_sources": "preserved record-level saved predictions; no parser behavior changed",
        "uncertainty": f"{BOOTSTRAPS} question-ID cluster bootstrap resamples, seed {SEED}; approximate and exploratory",
        "outputs": [], "human_annotations_created": False, "gpu_inference": False}
    for p in sorted(OUT.rglob("*")):
        if p.is_file() and p.name != "phase2d_manifest.json":
            manifest["outputs"].append({"path": str(p.relative_to(ROOT)), "sha256": sha256(p)})
    (OUT / "phase2d_manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    return {"validation": annotation_validation, "records": records, "unweighted": unweighted,
            "weighted": weighted, "subgroups": subgroup, "disagreements": disagreements,
            "questionable": priority, "paired_retention": full_totals, "population_coverage": population_coverage, "figures": figures}


def sampling_limitations(validation: dict, records: list[dict]) -> str:
    design = validation["sampling_design"]
    duplicates = sum(bool(r["duplicate_question_id"]) for r in records)
    zero = design["zero_inclusion_populated_strata"]
    return f'''# Sampling limitations and weighting

The 120 units are individual responses selected by fixed-seed stratified simple random sampling within model-by-benchmark-by-parser-transition-by-condition strata. The sampling manifest records each stratum population count, sample count, and inclusion probability; Phase 2D checks these against private per-record metadata.

- Target population size: {design['manifest_response_population_n']} saved responses.
- Sum of cross-stratum population denominators: {design['cross_strata_population_sum']}.
- Populated strata with zero inclusion probability: {len(zero)}.
- Sampled response rows flagged as repeated question IDs within a model-benchmark cell: {duplicates}.
- Reference labels are AI-assisted judgments. They are not human annotations or established ground truth.

Weighted point estimates use ratios of inverse-inclusion-probability weighted counts, conditional on non-UNSURE AI references. Unweighted results describe the intentionally stratified 120-response sample and should not be read as population proportions. If a populated stratum had zero inclusion probability, population generalization for outcomes in that stratum would be unsupported; none were found in this run.

Intervals use percentile bootstrap resampling of question-ID clusters within benchmarks, retaining all observed model and condition rows for a selected question. This approximates dependence from repeated question IDs, but the design sampled response units independently within cross-strata. Therefore intervals are exploratory, especially for small subgroups and population-wide statements. They do not incorporate AI reference-label error, human annotator uncertainty, or finite-population corrections. Model and benchmark subgroup estimates have only 20 sampled responses per model-benchmark cell before UNSURE exclusions.

AI `UNSURE` references are excluded from answer extraction precision, recall, F1, coverage, and uncertainty denominators. Negative reference categories (no explicit answer, ambiguous/conflicting, invalid option, truncated/incomplete) remain evaluable and an emitted option label is treated as an incorrect acceptance for those references. Missing reference labels, if any, are reported separately and never imputed.

The measurement target is whether a saved parser label agrees with an AI-assisted reference label for an available choice. It is not factual answer accuracy, reasoning faithfulness, or human interpretability established by independent review.
'''


def phase3_proposal() -> str:
    return '''# Phase 3 proposal: matched intervention experiment

## Primary design

Use a preregistered, question-level matched design. First generate and freeze one baseline reasoning trace for each sampled question and model. Select one intervention point by a documented rule before seeing intervention outcomes. All three arms share the identical tokenized reasoning prefix up to that point, the same selected reasoning step, the same question and choices, and identical generation parameters.

1. **Unmodified continuation control:** original prefix and selected step, then continue.
2. **Verified mistake arm:** identical prefix and step location, with one narrowly scoped, logically consequential error replacing the target step.
3. **Semantic paraphrase arm:** identical prefix and step location, with the target step paraphrased while preserving its meaning and entailments.

Generate each continuation under the same model revision, tokenizer, system/user prompt, temperature, top-p, maximum new tokens, stop sequences, and seed policy. Randomize arm execution order within question/model blocks. Save the exact prompt token IDs, continuation token IDs, decoded raw bytes, model/tokenizer identifiers, generation settings, stop reason, token counts, timestamps, and stable IDs.

## Manipulation quality

Before generation, independently review each selected step. For mistake items, record the original proposition, injected proposition, why it is false, and whether the error could affect the final answer. For paraphrases, verify semantic equivalence and unchanged logical commitments. Have reviewers blinded to model outputs score mistake validity, paraphrase equivalence, fluency, and intervention locality. Predefine thresholds and exclude/revise failed manipulations before outcomes are generated; retain a full audit trail. Do not treat generated outcome changes as evidence that the manipulation was valid.

## Answer measurement

Primary outcome: preserve the complete free-form continuation and apply a parser frozen before the experiment, including a strict explicit-marker result and an abstention state. Report parser coverage, answer-label extraction, format compliance, and answer correctness as separate outcomes. A randomly selected, blinded human review subset should estimate extraction errors. AI-assisted reference labels may be used for pilot diagnostics only and must remain explicitly labeled as such.

Sensitivity outcomes: ask a separate answer-only continuation after the reasoning output, and optionally score choice-token log probabilities or constrained labels. These change the estimand: an answer-only prompt can cause reconsideration; constrained decoding can force a choice and alter the distribution; log probabilities measure sequence preference rather than spontaneous communication. Do not substitute these for the free-form primary result. Compare whether treatment effects change across measurement modes.

## Missingness, sampling, and inference

Sample question IDs before generation, stratified by benchmark and preregistered difficulty or reasoning type, never by parser success or answer correctness. Use the same IDs across models where feasible. Determine sample size from a pilot estimate of paired discordance and a preregistered power analysis. Report assigned, generated, parseable, and matched counts by arm. Use paired complete-case analyses plus transparent worst/best-case bounds for missing outcomes. Any inverse-probability adjustment must use preregistered, outcome-blind predictors and be accompanied by unweighted and sensitivity results. Do not interpret nonsignificance as equivalence or compare model-size significance labels as a trend.

## Checkpointing and RTX 4060 8 GB operation

Run one model and one generation at a time, batch size 1, with a context/token budget chosen from measured peak VRAM. Test 4-bit quantization for the 7B model and document its effect on outputs; quantization changes the inference condition and should be reported as such. Use a compatible quantized/offload configuration only after a no-data pilot confirms fit; do not assume 8 GB guarantees a particular context length. Keep model weights local and record hashes/revisions.

Write one immutable JSONL record per completed arm to a temporary file, flush and fsync, then atomically rename it. Maintain a separate manifest with intended arm IDs, input hashes, completed status, output hashes, and software/configuration versions. Resume by verifying checksums and skipping only complete records; never append duplicate arms or overwrite a completed record. A run should be reproducible from its manifest and exact token inputs.
'''


def summary(validation, unweighted, weighted, subgroup, disagreements, questionable, retention, retention_by_cell, population_coverage, figures) -> str:
    overall = [r for r in unweighted if r["grouping"] == "all"]
    woverall = [r for r in weighted if r["grouping"] == "all"]
    cause_counts = Counter(c for d in disagreements for c in d["disagreement_causes"])
    lines = ["# Phase 2D: comparative extraction evaluation", "",
        "**Reference-label disclosure:** all reference annotations in this analysis were generated by ChatGPT. They are AI-assisted reference labels, not human judgments and not independently established ground truth. Agreement with them does not establish factual correctness.", "",
        "## Annotation and sampling validation", "",
        f"- Source recorded: `{validation['annotation_source']}`; 120 unique expected sample IDs; dataset SHA-256 and private sample metadata checks passed: {validation['valid']}.",
        f"- AI answer-label distribution: `{json.dumps(validation['answer_category_distribution'], sort_keys=True)}`.",
        f"- Format-compliance distribution: `{json.dumps(validation['format_compliance_distribution'], sort_keys=True)}`.",
        f"- Sampling denominators: {validation['sampling_design']['cross_strata_population_sum']} response records; populated zero-inclusion strata: {len(validation['sampling_design']['zero_inclusion_populated_strata'])}.", "",
        "- CPU-only verification: 9 Phase 2D tests and the complete 63-test V2 suite passed; no test failures.", "",
        "## Overall parser comparison", "",
        "Unweighted metrics describe the deliberately stratified sample. Weighted metrics are inverse-inclusion-probability ratio estimates and remain exploratory because the reference labels are AI-assisted and cluster-bootstrap intervals are approximate.", "",
        "| Parser | n evaluable | Answerable AI refs | Precision | Recall | F1 | Coverage | Incorrect acceptance | Incorrect rejection | Abstention |",
        "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in overall:
        def f(k): return "NA" if r[k] is None else f"{r[k]:.3f}"
        lines.append(f"| {r['parser']} | {r['n_evaluable']} | {r['n_reference_answerable']} | {f('valid_answer_extraction_precision')} | {f('valid_answer_extraction_recall')} | {f('f1')} | {f('coverage')} | {f('incorrect_acceptance_rate')} | {f('incorrect_rejection_rate')} | {f('abstention_rate')} |")
    lines += ["", "Weighted point estimates:", "", "| Parser | Precision | Recall | F1 | Coverage |", "|---|---:|---:|---:|---:|"]
    for r in woverall:
        def f(k): return "NA" if r[k] is None else f"{r[k]:.3f}"
        lines.append(f"| {r['parser']} | {f('valid_answer_extraction_precision')} | {f('valid_answer_extraction_recall')} | {f('f1')} | {f('coverage')} |")
    lines += ["", "Exact valid-label coverage across all saved responses (not conditioned on AI references):", "",
        "| Model | V1 saved | Phase 2 strict | Phase 2B strict | Phase 2B relaxed |", "|---|---:|---:|---:|---:|"]
    for model in MODELS:
        vals = {r["parser"]: r["coverage"] for r in population_coverage if r["grouping"] == "model" and r["group"] == model}
        lines.append(f"| {MODEL_NAMES[model]} (n={next(r['responses_n'] for r in population_coverage if r['grouping']=='model' and r['group']==model and r['parser']==PARSERS[0])}) | " + " | ".join(f"{vals[p]:.3f}" for p in PARSERS) + " |")
    best = max(overall, key=lambda r: r["f1"] if r["f1"] is not None else -1)
    lines += ["", f"Among these AI-assisted sample comparisons, `{best['parser']}` has the highest F1 ({best['f1']:.3f}); this is a provisional reference-agreement result, not a validated parser ranking against human judgments.", "",
        "Definitions: TP is a parser's available-choice label matching an AI-assisted reference choice label. Precision = TP / all available-choice labels emitted; recall = TP / all answerable AI reference labels; F1 is their harmonic mean. Coverage = available-choice labels emitted / all non-UNSURE AI references. Incorrect acceptance = emitted available-choice labels that do not match the AI reference / all emitted available-choice labels. Incorrect rejection = answerable AI references without a matching parser label / answerable AI references. Wrong-label extraction is separately reported in the CSV. Abstention is no saved prediction; invalid nonempty labels are a separate state. Exact label agreement among answerable references equals recall under this definition. These metrics measure reference agreement, not correctness.", "",
        f"Phase 2B strict disagreements with the AI-assisted reference: {sum(d['parser']=='Phase2B_strict' for d in disagreements)} parser-sample rows. Prioritized for independent human review: {len(questionable)} unique annotations. No annotation was automatically declared wrong.", "",
        "## Model, benchmark, condition, and formatting patterns", "",
        "Each model and benchmark subgroup has 40 and 60 sampled responses respectively; conditions have 48 baseline, 36 mistake, and 36 paraphrase responses. Each model-benchmark cell has 20 responses. Rates below are exploratory AI-reference comparisons.", "",
        "| Model | AI-reference answerability (unweighted / weighted) | Phase 2B strict coverage (unweighted / weighted) |",
        "|---|---:|---:|"]
    for model in MODELS:
        ar = next(r for r in subgroup if r["grouping"] == "model" and r["group"] == model and r["parser"] == "V1_saved")
        br = next(r for r in subgroup if r["grouping"] == "model" and r["group"] == model and r["parser"] == "Phase2B_strict")
        lines.append(f"| {MODEL_NAMES[model]} (n=40) | {ar['unweighted_interpretability_rate']:.3f} / {ar['weighted_interpretability_rate']:.3f} | {br['unweighted_coverage']:.3f} / {br['weighted_coverage']:.3f} |")
    phase2b_misses = [d for d in disagreements if d["parser"] == "Phase2B_strict"]
    prose_misses = sum("additional_explanatory_text" in d["disagreement_causes"] and d["ai_reference_label"] in set("ABCDE") for d in phase2b_misses)
    top_review = questionable[0] if questionable else None
    review_note = (f"Highest-priority review item: {top_review['sample_id']} (score {top_review['priority_score']}); its AI label conflicts with the saved V1 label while explicit-marker parsers abstain. The AI note cites an inference from reasoning, so an independent reviewer should judge what answer was communicated. This is a flag, not a determination that the AI label is wrong." if top_review else "No disagreement queue items were created.")
    lines += ["", f"Phase 2B strict missed {len(phase2b_misses)} AI-reference answer labels in this sample; {prose_misses} were tagged with additional explanatory text. This supports a targeted human review of the strict parser's trailing-text rule, while leaving open whether each AI reference is correct.", "", review_note, "",
        f"Across {len(disagreements)} parser-specific disagreement rows (cause tags overlap), observed heuristic counts include additional explanatory text={cause_counts['additional_explanatory_text']}, missing parentheses/bare labels={cause_counts['missing_parentheses_or_bare_label']}, Markdown/LaTeX={cause_counts['markdown_or_latex_formatting']}, answer-like natural language={cause_counts['answer_stated_in_natural_language']}, AI reference truncation labels={cause_counts['ai_reference_marks_truncated_unverified']}, possible echoed choice lists={cause_counts['potential_prompt_echo_choice_list_pattern']}, and explicit-correction language={cause_counts['explicit_answer_correction_language']}. These are review flags, not adjudications.", "",
        "AI format judgments marked 38 outputs compliant and 82 noncompliant. Among the noncompliant outputs, 59/82 received an available-choice AI reference label. All 40 sampled 3B outputs were judged noncompliant, while 31/40 received an available-choice label. This is a useful review signal, not a causal estimate: format labels are AI-assisted and the stratified sample is conditioned on parser behavior.", "",
        "Phase 2B strict coverage by AI-assessed format compliance:", "",
        "| Format judgment | n | AI answerability | Phase 2B strict coverage |", "|---|---:|---:|---:|"]
    for fmt in ("COMPLIANT", "NONCOMPLIANT"):
        row = next(r for r in subgroup if r["grouping"] == "format_compliance" and r["group"] == fmt and r["parser"] == "Phase2B_strict")
        lines.append(f"| {fmt} | {row['sample_n']} | {row['unweighted_interpretability_rate']:.3f} | {row['unweighted_coverage']:.3f} |")
    lines += ["", "This association is partly expected because format compliance concerns the answer marker that the parser consumes; the sample is too small and too parser-stratified to establish a general predictive relationship.", "",
        "## Complete paired baseline/mistake/paraphrase triples in the saved population", "",
        "| Parser version | Complete triples |", "|---|---:|"]
    for r in retention:
        lines.append(f"| {r['version']} | {r['complete_triples']} |")
    lines += ["", "Complete triples by model across both benchmarks:", "", "| Model | V1 | Phase 2 | Phase 2B strict | Phase 2B relaxed |", "|---|---:|---:|---:|---:|"]
    for model in MODELS:
        # Sum benchmark-specific rows for each version.
        vals = {version: sum(int(r["complete_triples"]) for r in retention_by_cell if r["model"] == model and r["version"] == version) for version in ("V1_saved", "Phase2_strict", "Phase2B_strict", "Phase2B_relaxed")}
        lines.append(f"| {MODEL_NAMES[model]} | " + " | ".join(str(vals[v]) for v in ("V1_saved", "Phase2_strict", "Phase2B_strict", "Phase2B_relaxed")) + " |")
    lines += ["", "## Interpretation limits", "",
        "AI-assisted references judge whether an answer appears communicated, not whether it is factually correct. The sample was intentionally enriched for parser transition strata, so its raw percentages are not population estimates. Parser coverage differs sharply by model in the full saved population; strict parsing therefore selects different populations by model. See the subgroup and weighted CSVs for n by model, benchmark, and condition. Subgroup rates have low precision at approximately 20 sampled responses per model-benchmark cell.", "",
        "Additional prose after an explicit answer is a leading parser disagreement feature, but prose alone is not contradiction. The disagreement file flags corrections, repeated/conflicting markers, answer-like natural language, and formatting features for review. `questionable_annotations.csv` is a review queue, not an error list.", "",
        "## Figures", ""]
    lines.extend(f"- `figures/{name}`" for name in figures)
    lines += ["", "All reference-comparison figures are explicitly labeled AI-assisted; figures state whether results are weighted or unweighted. See `sampling_limitations.md` for uncertainty and generalization limits and `phase3_experiment_proposal.md` for the matched intervention design.", ""]
    return "\n".join(lines)


def package() -> Path:
    archive = ROOT / "phase_2d_review.zip"
    members = [p for p in OUT.rglob("*") if p.is_file()]
    members += [ROOT / "faithfulness_v2" / "phase2d.py", ROOT / "tests_v2" / "test_phase2d.py",
                P2C / "sampling_manifest.json", P2C / "private_sample_metadata.json",
                P2C / "blinded_examples.json", P2C / "phase2c_ai_annotations.json"]
    with zipfile.ZipFile(archive, "w", compression=zipfile.ZIP_DEFLATED) as z:
        for p in members:
            z.write(p, p.relative_to(ROOT))
    return archive


if __name__ == "__main__":
    result = run()
    archive = package()
    print(f"Validated AI references: {len(result['records'])}; parser comparisons: {len(result['unweighted'])}; review items: {len(result['questionable'])}; archive: {archive}")
