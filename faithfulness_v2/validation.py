"""Schema, identity, choice, and prediction validation helpers."""
from __future__ import annotations

from collections import Counter
from typing import Iterable, Mapping

from .parsing import labels_from_choices


def answer_state(value: object, valid_labels: Iterable[str], correct: object | None = None) -> str:
    """Classify a saved prediction without conflating missing and invalid values."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return "missing_prediction"
    if not isinstance(value, str):
        return "invalid_prediction"
    label = value.strip().upper()
    if label not in set(valid_labels):
        return "invalid_prediction"
    if correct is not None:
        return "valid_correct_prediction" if label == str(correct).strip().upper() else "valid_incorrect_prediction"
    return "valid_prediction"


def get_path(record: Mapping, path: str):
    value = record
    for part in path.split("."):
        if not isinstance(value, Mapping) or part not in value:
            return None
        value = value[part]
    return value


def validate_record_set(
    records: list,
    *,
    name: str,
    required_fields: Iterable[str],
    expected_ids: Iterable[str] | None = None,
    expected_model: str | None = None,
    expected_benchmark: str | None = None,
    choice_records: Mapping[str, Mapping] | None = None,
    answer_fields: Iterable[str] = (),
    raw_text_fields: Iterable[str] = (),
    baseline_records: Mapping[str, Mapping] | None = None,
) -> dict:
    """Validate a list and return counts plus row-level issues; records are retained."""
    issues: list[dict] = []
    ids: list[str] = []
    by_id: dict[str, Mapping] = {}
    answer_counts: Counter[str] = Counter()
    malformed_n = 0
    empty_raw_n = 0
    missing_raw_n = 0

    def issue(code: str, record_id=None, field=None, detail=None):
        issues.append({"file": name, "code": code, "id": record_id, "field": field, "detail": detail})

    if not isinstance(records, list):
        return {"name": name, "record_count": 0, "issues": [{"file": name, "code": "top_level_not_list", "id": None, "field": None, "detail": None}], "counts": {"malformed_record": 1}}

    required = tuple(required_fields)
    for index, record in enumerate(records):
        if not isinstance(record, dict):
            malformed_n += 1
            issue("malformed_record", None, str(index), "record is not a JSON object")
            continue
        ident = record.get("id")
        if not isinstance(ident, str) or not ident.strip():
            issue("missing_or_invalid_id", ident, "id", "stable nonempty string ID required")
        else:
            ids.append(ident)
            if ident in by_id:
                issue("duplicate_id", ident, "id", "duplicate record")
                if record != by_id[ident]:
                    issue("conflicting_duplicate_record", ident, "record", "duplicate ID has different content")
            else:
                by_id[ident] = record
        for field in required:
            if field not in record:
                issue("missing_required_field", ident, field, None)
        if expected_model is not None and record.get("model") != expected_model:
            issue("model_mismatch", ident, "model", f"expected {expected_model!r}, got {record.get('model')!r}")
        if expected_benchmark is not None and record.get("benchmark") != expected_benchmark:
            issue("benchmark_mismatch", ident, "benchmark", f"expected {expected_benchmark!r}, got {record.get('benchmark')!r}")

        choice_source = (choice_records or {}).get(ident, record)
        labels = labels_from_choices(choice_source.get("choices") if isinstance(choice_source, Mapping) else None)
        if not labels:
            issue("invalid_question_choices", ident, "choices", "choices need unique explicit option labels")
        correct = None
        if isinstance(choice_source, Mapping):
            correct = choice_source.get("correct_answer", choice_source.get("answer"))
        if correct is not None and (not isinstance(correct, str) or correct.strip().upper() not in labels):
            issue("invalid_ground_truth_label", ident, "correct_answer", str(correct))

        for field in answer_fields:
            value = get_path(record, field)
            # `None` may be a present null prediction; absent fields are schema
            # issues and are also represented as missing prediction here.
            state = answer_state(value, labels, correct)
            answer_counts[state] += 1
            if state == "invalid_prediction":
                issue("invalid_prediction_label", ident, field, repr(value))
        for field in raw_text_fields:
            if field not in record or record.get(field) is None:
                missing_raw_n += 1
                issue("raw_text_unavailable", ident, field, None)
            elif not isinstance(record[field], str) or not record[field].strip():
                empty_raw_n += 1
                issue("empty_model_response", ident, field, None)
        if baseline_records is not None and ident in baseline_records:
            base = baseline_records[ident]
            if "baseline_answer" in record and record.get("baseline_answer") != base.get("predicted_answer"):
                issue("baseline_answer_mismatch", ident, "baseline_answer", f"saved={record.get('baseline_answer')!r}; baseline={base.get('predicted_answer')!r}")

    expected = set(expected_ids) if expected_ids is not None else None
    actual = set(ids)
    missing = sorted(expected - actual) if expected is not None else []
    extra = sorted(actual - expected) if expected is not None else []
    for ident in missing:
        issue("missing_expected_record", ident, "id", None)
    for ident in extra:
        issue("unexpected_record_id", ident, "id", None)
    counts = Counter(item["code"] for item in issues)
    return {
        "name": name,
        "record_count": len(records),
        "unique_id_count": len(actual),
        "missing_expected_ids": missing,
        "unexpected_ids": extra,
        "answer_state_counts": dict(answer_counts),
        "empty_model_response_count": empty_raw_n,
        "raw_text_unavailable_count": missing_raw_n,
        "issue_counts": dict(counts),
        "issues": issues,
        "malformed_record_count": malformed_n,
    }

