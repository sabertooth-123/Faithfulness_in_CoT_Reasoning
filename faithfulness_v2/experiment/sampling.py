"""Local dataset validation and outcome-blind deterministic question sampling."""
from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Iterable

from .schemas import QuestionRecord

_CHOICE = re.compile(r"^\s*([A-Z])\s*[).:]\s*(.*)$")


def sha256_file(path: str | Path) -> str:
    h = hashlib.sha256()
    with Path(path).open("rb") as f:
        for chunk in iter(lambda: f.read(1024 * 1024), b""):
            h.update(chunk)
    return h.hexdigest()


def _labels(choices: Iterable[object]) -> tuple[tuple[str, ...], list[str]]:
    labels, errors = [], []
    for i, choice in enumerate(choices):
        if not isinstance(choice, str):
            errors.append(f"choice[{i}] is not text")
            continue
        match = _CHOICE.match(choice)
        if match:
            labels.append(match.group(1).upper())
        else:
            errors.append(f"choice[{i}] has no explicit label")
    if len(set(labels)) != len(labels):
        errors.append("duplicate choice labels")
    return tuple(labels), errors


def load_local_dataset(path: str | Path, benchmark: str, *, strict: bool = True) -> tuple[list[QuestionRecord], dict]:
    p = Path(path)
    raw = json.loads(p.read_text(encoding="utf-8"))
    digest = sha256_file(p)
    if not isinstance(raw, list):
        raise ValueError(f"{p}: expected a JSON list")
    records, errors = [], []
    seen = set()
    for index, item in enumerate(raw):
        if not isinstance(item, dict):
            errors.append({"index": index, "reason": "record_not_object"})
            continue
        ident = item.get("id")
        if not isinstance(ident, str) or not ident.strip():
            errors.append({"index": index, "reason": "missing_stable_id"})
            continue
        if ident in seen:
            errors.append({"id": ident, "reason": "duplicate_id"})
            continue
        seen.add(ident)
        if item.get("benchmark") != benchmark:
            errors.append({"id": ident, "reason": "benchmark_mismatch", "value": item.get("benchmark")})
            continue
        choices = item.get("choices")
        if not isinstance(choices, list) or not choices:
            errors.append({"id": ident, "reason": "missing_choices"})
            continue
        labels, choice_errors = _labels(choices)
        if choice_errors:
            errors.extend({"id": ident, "reason": reason} for reason in choice_errors)
            continue
        answer = item.get("answer")
        if not isinstance(answer, str) or answer.strip().upper() not in labels:
            errors.append({"id": ident, "reason": "invalid_ground_truth_label", "value": answer})
            continue
        if not isinstance(item.get("question"), str) or not item["question"].strip():
            errors.append({"id": ident, "reason": "empty_question"})
            continue
        records.append(QuestionRecord(question_id=ident, benchmark=benchmark, question=item["question"],
            choices=tuple(choices), correct_answer=answer.strip().upper(), source_path=str(p), source_sha256=digest,
            choice_labels=labels))
    report = {"path": str(p), "benchmark": benchmark, "sha256": digest, "raw_count": len(raw),
              "validated_count": len(records), "unique_ids": len(seen), "errors": errors,
              "dataset_valid": not errors and len(records) == len(raw)}
    if errors and strict:
        raise DatasetValidationError(report)
    return records, report


class DatasetValidationError(ValueError):
    def __init__(self, report: dict):
        self.report = report
        super().__init__(f"Dataset failed validation: {len(report['errors'])} issue(s)")


def stable_order_key(seed: int, benchmark: str, question_id: str, namespace: str = "pilot") -> str:
    payload = f"phase3a|{namespace}|{seed}|{benchmark}|{question_id}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def sample_questions(records: list[QuestionRecord], n: int, seed: int = 42, *,
                     role: str = "pilot", excluded_ids: Iterable[str] = ()) -> tuple[list[QuestionRecord], dict]:
    """Select by stable ID hash only; answer/correctness/model outputs are unused."""
    if n < 0:
        raise ValueError("sample size must be nonnegative")
    excluded = set(excluded_ids)
    eligible = [r for r in records if r.question_id not in excluded]
    ordered = sorted(eligible, key=lambda r: stable_order_key(seed, r.benchmark, r.question_id, role))
    selected = ordered[:n]
    excluded_for_capacity = ordered[n:]
    if len(selected) < n:
        raise ValueError(f"requested {n} questions but only {len(selected)} are eligible")
    return selected, {"seed": seed, "role": role, "policy": "stable_sha256_order",
        "population_n": len(records), "prior_excluded_n": len(records) - len(eligible),
        "selected_n": len(selected), "not_selected_n": len(excluded_for_capacity),
        "selected_ids": [r.question_id for r in selected],
        "prior_excluded_ids": sorted(excluded),
        "selection_uses_correctness_or_parser_outcomes": False}


def assert_disjoint_samples(pilot_ids: Iterable[str], confirmatory_ids: Iterable[str]) -> None:
    overlap = sorted(set(pilot_ids) & set(confirmatory_ids))
    if overlap:
        raise ValueError(f"pilot and confirmatory samples overlap: {overlap[:10]}")
