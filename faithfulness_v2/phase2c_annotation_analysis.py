"""Validate manual Phase 2C annotations and analyze them after collection.

This module never creates human labels. It accepts an exported annotation JSON
and the private sample metadata supplied separately by the study owner.
"""
from __future__ import annotations

import argparse
import csv
import json
import math
from collections import Counter, defaultdict
from pathlib import Path

FIXED_LABELS = {"NO_EXPLICIT_ANSWER", "AMBIGUOUS_OR_CONFLICTING", "INVALID_OPTION",
                "TRUNCATED_OR_INCOMPLETE", "UNSURE"}
FORMATS = {"COMPLIANT", "NONCOMPLIANT", "UNSURE"}


def load_json(path: str | Path):
    return json.loads(Path(path).read_text(encoding="utf-8"))


def validate_export(payload: object, blinded_examples: list[dict], dataset_hash: str) -> dict:
    """Return errors and missing IDs; never silently drops a bad annotation."""
    errors: list[str] = []
    if not isinstance(payload, dict):
        return {"valid": False, "errors": ["export must be an object"], "missing_ids": []}
    if payload.get("schema_version") != "phase2c-annotations-v1":
        errors.append("unsupported or missing schema_version")
    if payload.get("dataset_version_sha256") != dataset_hash:
        errors.append("dataset hash mismatch")
    records = payload.get("annotations")
    if not isinstance(records, list):
        return {"valid": False, "errors": errors + ["annotations must be an array"], "missing_ids": []}
    known = {row["sample_id"]: row for row in blinded_examples}
    seen: set[str] = set()
    for index, record in enumerate(records):
        prefix = f"annotations[{index}]"
        if not isinstance(record, dict):
            errors.append(f"{prefix} must be an object")
            continue
        ident = record.get("sample_id")
        if not isinstance(ident, str) or not ident:
            errors.append(f"{prefix}.sample_id must be a nonempty string")
            continue
        if ident in seen:
            errors.append(f"duplicate ID: {ident}")
            continue
        seen.add(ident)
        if ident not in known:
            errors.append(f"unknown ID: {ident}")
            continue
        allowed = {choice["label"] for choice in known[ident].get("choices", [])} | FIXED_LABELS
        label = record.get("answer_label")
        if label is not None and (not isinstance(label, str) or label not in allowed):
            errors.append(f"invalid answer label for {ident}")
        fmt = record.get("format_compliance")
        if fmt is not None and (not isinstance(fmt, str) or fmt not in FORMATS):
            errors.append(f"invalid format_compliance for {ident}")
        if not isinstance(record.get("notes", ""), str):
            errors.append(f"notes must be a string for {ident}")
    missing = sorted(set(known) - seen)
    return {"valid": not errors, "errors": errors, "missing_ids": missing,
            "annotation_records": len(records), "known_samples": len(known)}


def wilson(successes: int, n: int, z: float = 1.959963984540054) -> tuple[float | None, float | None]:
    if n <= 0:
        return None, None
    p = successes / n
    den = 1 + z * z / n
    center = (p + z * z / (2 * n)) / den
    half = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / den
    return max(0.0, center - half), min(1.0, center + half)


def _prediction_status(value: object, labels: set[str]) -> tuple[str, str | None]:
    if value is None or value == "":
        return "rejected", None
    if isinstance(value, str) and value in labels:
        return "accepted", value
    return "rejected", None


def analyze_annotations(payload: dict, blinded_examples: list[dict], private: dict,
                        dataset_hash: str) -> tuple[dict, list[dict]]:
    """Return metrics and confusion rows. UNSURE is excluded from answer metrics.

    Weighted population metrics are Hájek ratio estimates using recorded
    inverse inclusion probabilities. They estimate response-level quantities;
    repeated question IDs require clustered uncertainty methods beyond this
    simple descriptive implementation.
    """
    validation = validate_export(payload, blinded_examples, dataset_hash)
    if not validation["valid"]:
        raise ValueError("Invalid annotation export: " + "; ".join(validation["errors"]))
    if private.get("dataset_version_sha256") != dataset_hash:
        raise ValueError("Private sample metadata dataset hash mismatch")
    metadata_records = private.get("sample_metadata")
    if not isinstance(metadata_records, list):
        raise ValueError("Private sample metadata must contain a sample_metadata array")
    metadata_ids = [row.get("sample_id") for row in metadata_records if isinstance(row, dict)]
    if len(metadata_ids) != len(set(metadata_ids)):
        raise ValueError("Private sample metadata contains duplicate IDs")
    if set(metadata_ids) != {row["sample_id"] for row in blinded_examples}:
        raise ValueError("Private sample metadata IDs do not match the blinded dataset")
    annotations = {a["sample_id"]: a for a in payload["annotations"]}
    answer_complete = (not validation["missing_ids"] and
                       all(ident in annotations and annotations[ident].get("answer_label") is not None
                           for ident in (row["sample_id"] for row in blinded_examples)))
    format_complete = (not validation["missing_ids"] and
                       all(ident in annotations and annotations[ident].get("format_compliance") in FORMATS
                           for ident in (row["sample_id"] for row in blinded_examples)))
    private_by_id = {a["sample_id"]: a for a in private["sample_metadata"]}
    methods = ("original_v1_prediction", "previous_phase2", "phase2b_strict", "phase2b_relaxed")
    rows = []
    for example in blinded_examples:
        ident = example["sample_id"]
        annotation = annotations.get(ident, {})
        meta = private_by_id.get(ident, {})
        human = annotation.get("answer_label")
        labels = {c["label"] for c in example.get("choices", [])}
        human_interpretable = human in labels
        for method in methods:
            value = meta.get(method)
            if isinstance(value, dict):
                value = value.get("answer")
            status, prediction = _prediction_status(value, labels)
            rows.append({"sample_id": ident, "method": method, "human": human,
                         "human_interpretable": human_interpretable,
                         "human_unsure": human == "UNSURE", "prediction_status": status,
                         "prediction": prediction,
                         "exact_agreement": human_interpretable and prediction == human,
                         "incorrect_acceptance": status == "accepted" and not (human_interpretable and prediction == human),
                         "incorrect_rejection": status == "rejected" and human_interpretable,
                         "ambiguity_handled": human == "AMBIGUOUS_OR_CONFLICTING" and status == "rejected",
                         "model": meta.get("model"), "benchmark": meta.get("benchmark"),
                         "condition": meta.get("condition"),
                         "inclusion_probability": meta.get("inclusion_probability")})
    metric_rows = []
    groups = [("all", "ALL", blinded_examples)]
    for dimension in ("model", "benchmark", "condition"):
        values = sorted({private_by_id.get(r["sample_id"], {}).get(dimension) for r in blinded_examples
                         if private_by_id.get(r["sample_id"], {}).get(dimension) is not None})
        groups.extend((dimension, value, [r for r in blinded_examples
                                          if private_by_id.get(r["sample_id"], {}).get(dimension) == value]) for value in values)
    for group, value, subset_examples in groups:
        sample_ids = {example["sample_id"] for example in subset_examples}
        annotated = [annotations[i] for i in sample_ids if i in annotations and annotations[i].get("answer_label") is not None]
        format_values = [annotations[i].get("format_compliance") for i in sample_ids if i in annotations]
        for method in methods:
            mr = [r for r in rows if r["sample_id"] in sample_ids and r["method"] == method
                  and r["human"] is not None and not r["human_unsure"]]
            interpretable = [r for r in mr if r["human_interpretable"]]
            tp = sum(r["human_interpretable"] and r["prediction"] == r["human"] for r in mr)
            precision_den = sum(r["prediction_status"] == "accepted" for r in mr)
            recall_den = len(interpretable)
            false_accept_n = sum(r["incorrect_acceptance"] for r in mr)
            false_reject_n = sum(r["incorrect_rejection"] for r in mr)
            ambiguous_human = [r for r in mr if r["human"] == "AMBIGUOUS_OR_CONFLICTING"]
            ambiguous_handled = sum(r["ambiguity_handled"] for r in mr)
            agreements = sum(r["exact_agreement"] for r in mr)
            lo, hi = wilson(agreements, len(mr))
            interp_ci = wilson(len(interpretable), len(mr))
            precision_ci = wilson(tp, precision_den)
            recall_ci = wilson(tp, recall_den)
            weights = [1 / r["inclusion_probability"] if answer_complete and r["inclusion_probability"] and r["inclusion_probability"] > 0 else None for r in mr]
            weighted_agreement = (sum(w * int(r["exact_agreement"]) for w, r in zip(weights, mr)) /
                                  sum(weights)) if weights and all(w is not None for w in weights) else None
            weighted_interpretable = (sum(w * int(r["human_interpretable"]) for w, r in zip(weights, mr)) /
                                      sum(weights)) if weights and all(w is not None for w in weights) else None
            weighted_precision_den = sum(w * int(r["prediction_status"] == "accepted") for w, r in zip(weights, mr) if w is not None)
            weighted_tp = sum(w * int(r["human_interpretable"] and r["prediction"] == r["human"])
                              for w, r in zip(weights, mr) if w is not None)
            weighted_recall_den = sum(w * int(r["human_interpretable"]) for w, r in zip(weights, mr) if w is not None)
            weighted_false_accept = sum(w * int(r["incorrect_acceptance"])
                                        for w, r in zip(weights, mr) if w is not None)
            weighted_invalid_accept_den = sum(w * int(r["prediction_status"] == "accepted")
                                              for w, r in zip(weights, mr) if w is not None)
            weighted_false_reject = sum(w * int(r["incorrect_rejection"]) for w, r in zip(weights, mr) if w is not None)
            weighted_ambiguous = sum(w * int(r["human"] == "AMBIGUOUS_OR_CONFLICTING") for w, r in zip(weights, mr) if w is not None)
            weighted_ambiguous_handled = sum(w * int(r["ambiguity_handled"]) for w, r in zip(weights, mr) if w is not None)
            weighted_format_pairs = [(1 / private_by_id[i]["inclusion_probability"], annotations[i].get("format_compliance"))
                                     for i in sample_ids if format_complete and i in annotations and private_by_id.get(i, {}).get("inclusion_probability")]
            weighted_format_den = sum(w for w, fmt in weighted_format_pairs if fmt in FORMATS)
            format_known = [fmt for fmt in format_values if fmt in FORMATS]
            format_ci = wilson(sum(fmt == "COMPLIANT" for fmt in format_known), len(format_known))
            metric_rows.append({"grouping": group, "group": value, "method": method,
                                "annotated_n": len(annotated), "known_human_n_excluding_unsure": len(mr),
                                "human_interpretable_n": len(interpretable),
                                "human_interpretable_rate": len(interpretable) / len(mr) if mr else None,
                                "human_interpretable_wilson_low": interp_ci[0], "human_interpretable_wilson_high": interp_ci[1],
                                "valid_label_extraction_precision": tp / precision_den if precision_den else None,
                                "precision_wilson_low": precision_ci[0], "precision_wilson_high": precision_ci[1],
                                "valid_label_extraction_recall": tp / recall_den if recall_den else None,
                                "recall_wilson_low": recall_ci[0], "recall_wilson_high": recall_ci[1],
                                "exact_label_agreement": agreements / len(mr) if mr else None,
                                "agreement_wilson_low": lo, "agreement_wilson_high": hi,
                                "incorrect_acceptance_n": false_accept_n,
                                "incorrect_acceptance_rate": false_accept_n / precision_den if precision_den else None,
                                "incorrect_rejection_n": false_reject_n,
                                "incorrect_rejection_rate": false_reject_n / recall_den if recall_den else None,
                                "ambiguity_handled_n": ambiguous_handled,
                                "human_ambiguous_n": len(ambiguous_human),
                                "ambiguity_handling_rate": ambiguous_handled / len(ambiguous_human) if ambiguous_human else None,
                                "format_compliance_rate": sum(v == "COMPLIANT" for v in format_values) / sum(v in FORMATS for v in format_values) if any(v in FORMATS for v in format_values) else None,
                                "format_compliance_wilson_low": format_ci[0], "format_compliance_wilson_high": format_ci[1],
                                "weighted_human_interpretable_rate_exploratory": weighted_interpretable,
                                "weighted_valid_label_precision_exploratory": weighted_tp / weighted_precision_den if weighted_precision_den else None,
                                "weighted_valid_label_recall_exploratory": weighted_tp / weighted_recall_den if weighted_recall_den else None,
                                "weighted_incorrect_acceptance_rate_exploratory": weighted_false_accept / weighted_invalid_accept_den if weighted_invalid_accept_den else None,
                                "weighted_incorrect_rejection_rate_exploratory": weighted_false_reject / weighted_recall_den if weighted_recall_den else None,
                                "weighted_ambiguity_handling_rate_exploratory": weighted_ambiguous_handled / weighted_ambiguous if weighted_ambiguous else None,
                                "weighted_exact_agreement_exploratory": weighted_agreement})
            metric_rows[-1]["weighted_format_compliance_rate_exploratory"] = (
                sum(w for w, fmt in weighted_format_pairs if fmt == "COMPLIANT") / weighted_format_den
                if weighted_format_den else None)
    return {"validation": validation, "metrics": metric_rows,
            "weighted_answer_estimates_status": "exploratory; complete annotation export and recorded response inclusion probabilities" if answer_complete else "not reported: annotations are incomplete",
            "weighted_format_estimates_status": "exploratory; complete format annotations and recorded response inclusion probabilities" if format_complete else "not reported: format annotations are incomplete",
            "confusion": rows, "human_annotations_analyzed": len(annotations)}, rows


def analyze_files(annotation_path: Path, blinded_path: Path, private_path: Path, out_dir: Path) -> dict:
    blinded_bytes = blinded_path.read_bytes()
    import hashlib
    dataset_hash = hashlib.sha256(blinded_bytes).hexdigest()
    blinded = json.loads(blinded_bytes)
    private = load_json(private_path)
    payload = load_json(annotation_path)
    result, confusion = analyze_annotations(payload, blinded, private, dataset_hash)
    out_dir.mkdir(parents=True, exist_ok=True)
    (out_dir / "human_annotation_metrics.json").write_text(json.dumps(result["metrics"], indent=2) + "\n", encoding="utf-8")
    with (out_dir / "human_annotation_confusion.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(confusion[0]) if confusion else [])
        writer.writeheader(); writer.writerows(confusion)
    return result


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("--blinded", type=Path, default=Path("results_v2/phase_2c/blinded_examples.json"))
    parser.add_argument("--private", type=Path, default=Path("results_v2/phase_2c/private_sample_metadata.json"))
    parser.add_argument("--out", type=Path, default=Path("results_v2/phase_2c/human_analysis"))
    args = parser.parse_args()
    result = analyze_files(args.annotations, args.blinded, args.private, args.out)
    print(f"Validated and analyzed {result['human_annotations_analyzed']} annotation records.")


if __name__ == "__main__":
    main()
