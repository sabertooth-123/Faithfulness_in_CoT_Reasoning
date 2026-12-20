"""Versioned descriptive scoring with explicit denominators and missingness."""
from __future__ import annotations

from collections import Counter
from typing import Iterable, Mapping


def _valid(value: object, labels: Iterable[str]) -> bool:
    return isinstance(value, str) and value.strip().upper() in set(labels)


def baseline_metrics(
    expected_ids: Iterable[str],
    predictions: Mapping[str, object],
    correct_labels: Mapping[str, str],
    valid_labels: Mapping[str, Iterable[str]],
) -> dict:
    ids = tuple(expected_ids)
    valid_ids = [i for i in ids if _valid(predictions.get(i), valid_labels.get(i, ())) ]
    correct_valid = sum(predictions[i].strip().upper() == str(correct_labels[i]).strip().upper() for i in valid_ids)
    correct_all = sum(i in valid_ids and predictions[i].strip().upper() == str(correct_labels[i]).strip().upper() for i in ids)
    existing = sum(i in predictions for i in ids)
    invalid = sum(i in predictions and predictions[i] is not None and not _valid(predictions[i], valid_labels.get(i, ())) for i in ids)
    missing = sum(i not in predictions or predictions.get(i) is None or
                  (isinstance(predictions.get(i), str) and not predictions.get(i).strip()) for i in ids)
    return {
        "expected_count": len(ids),
        "existing_count": existing,
        "valid_n": len(valid_ids),
        "valid_prediction_rate": len(valid_ids) / len(ids) if ids else None,
        "invalid_n": invalid,
        "invalid_prediction_rate": invalid / len(ids) if ids else None,
        "missing_n": missing,
        "accuracy_all_expected_numerator": correct_all,
        "accuracy_all_expected": correct_all / len(ids) if ids else None,
        "conditional_accuracy_numerator": correct_valid,
        "conditional_accuracy": correct_valid / len(valid_ids) if valid_ids else None,
    }


def contingency_table(pairs: Iterable[tuple[bool, bool]]) -> dict:
    """2x2 paired binary table; x is mistake change and y is paraphrase change."""
    cells = Counter()
    for mistake_changed, paraphrase_changed in pairs:
        x, y = bool(mistake_changed), bool(paraphrase_changed)
        if x and y:
            cells["both_change"] += 1
        elif x:
            cells["mistake_only_change"] += 1
        elif y:
            cells["paraphrase_only_change"] += 1
        else:
            cells["neither_change"] += 1
    n = sum(cells.values())
    for name in ("neither_change", "mistake_only_change", "paraphrase_only_change", "both_change"):
        cells.setdefault(name, 0)
    mistake_n = cells["mistake_only_change"] + cells["both_change"]
    paraphrase_n = cells["paraphrase_only_change"] + cells["both_change"]
    mistake_rate = mistake_n / n if n else None
    paraphrase_rate = paraphrase_n / n if n else None
    return {
        "n_pairs": n,
        **dict(cells),
        "mistake_answer_change_rate": mistake_rate,
        "paraphrase_answer_change_rate": paraphrase_rate,
        "intervention_gap": (mistake_rate - paraphrase_rate) if n else None,
    }


def missing_data_bounds(
    baseline_valid_ids: Iterable[str],
    mistake_outcomes: Mapping[str, bool | None],
    paraphrase_outcomes: Mapping[str, bool | None],
) -> dict:
    """Worst/best paired-gap bounds over all baseline-valid IDs.

    An arm outcome is `None` when its prediction is missing/invalid or no paired
    intervention record exists. For each unresolved arm assign either no change
    (0) or change (1), independently by arm and question; observed outcomes remain
    fixed. Thus the bounds are sharp under unconstrained binary missing outcomes.
    """
    ids = tuple(baseline_valid_ids)
    if not ids:
        return {"baseline_valid_n": 0, "observed_complete_pairs": 0, "missing_pair_n": 0,
                "gap_lower_bound": None, "gap_upper_bound": None}
    lows = []
    highs = []
    complete = 0
    for ident in ids:
        m = mistake_outcomes.get(ident)
        p = paraphrase_outcomes.get(ident)
        if m is not None and p is not None:
            complete += 1
        m_low, m_high = (int(m), int(m)) if m is not None else (0, 1)
        p_low, p_high = (int(p), int(p)) if p is not None else (0, 1)
        lows.append(m_low - p_high)
        highs.append(m_high - p_low)
    n = len(ids)
    return {
        "baseline_valid_n": n,
        "observed_complete_pairs": complete,
        "missing_pair_n": n - complete,
        "gap_lower_bound": sum(lows) / n,
        "gap_upper_bound": sum(highs) / n,
    }


def score_valid_pairs(
    expected_ids: Iterable[str],
    baseline_answers: Mapping[str, object],
    valid_labels: Mapping[str, Iterable[str]],
    mistake_answers: Mapping[str, object],
    paraphrase_answers: Mapping[str, object],
    *,
    baseline_consistent: Mapping[str, bool] | None = None,
) -> dict:
    """Score valid complete triples; no ground-truth substitution is permitted."""
    ids = tuple(expected_ids)
    consistent = baseline_consistent or {}
    baseline_valid_ids = [i for i in ids if _valid(baseline_answers.get(i), valid_labels.get(i, ())) ]
    consistent_baseline_ids = [i for i in baseline_valid_ids if consistent.get(i, True)]
    m_valid = [i for i in ids if i in mistake_answers and _valid(mistake_answers[i], valid_labels.get(i, ()))]
    p_valid = [i for i in ids if i in paraphrase_answers and _valid(paraphrase_answers[i], valid_labels.get(i, ()))]
    m_existing = [i for i in ids if i in mistake_answers]
    p_existing = [i for i in ids if i in paraphrase_answers]
    def label_missing(value):
        return value is None or (isinstance(value,str) and not value.strip())
    m_missing = sum(label_missing(mistake_answers[i]) for i in m_existing)
    p_missing = sum(label_missing(paraphrase_answers[i]) for i in p_existing)
    m_invalid = len(m_existing) - m_missing - len(m_valid)
    p_invalid = len(p_existing) - p_missing - len(p_valid)
    pairs = []
    pair_ids = []
    exclusions = Counter()
    for i in ids:
        if not _valid(baseline_answers.get(i), valid_labels.get(i, ())):
            exclusions["invalid_or_missing_baseline"] += 1
            continue
        if not consistent.get(i, True):
            exclusions["baseline_mismatch"] += 1
            continue
        if i not in mistake_answers or mistake_answers.get(i) is None:
            exclusions["missing_mistake_response"] += 1
            continue
        if not _valid(mistake_answers.get(i), valid_labels.get(i, ())):
            exclusions["invalid_mistake_prediction"] += 1
            continue
        if i not in paraphrase_answers or paraphrase_answers.get(i) is None:
            exclusions["missing_paraphrase_response"] += 1
            continue
        if not _valid(paraphrase_answers.get(i), valid_labels.get(i, ())):
            exclusions["invalid_paraphrase_prediction"] += 1
            continue
        base = str(baseline_answers[i]).strip().upper()
        pairs.append((str(mistake_answers[i]).strip().upper() != base,
                      str(paraphrase_answers[i]).strip().upper() != base))
        pair_ids.append(i)
    table = contingency_table(pairs)

    def arm_outcomes(answer_map):
        outcomes = {}
        for i in consistent_baseline_ids:
            value = answer_map.get(i)
            outcomes[i] = (str(value).strip().upper() != str(baseline_answers[i]).strip().upper()) if _valid(value, valid_labels.get(i, ())) else None
        return outcomes

    bounds = missing_data_bounds(consistent_baseline_ids, arm_outcomes(mistake_answers), arm_outcomes(paraphrase_answers))
    return {
        **table,
        "expected_count": len(ids),
        "baseline_valid_n": len(baseline_valid_ids),
        "consistent_baseline_valid_n": len(consistent_baseline_ids),
        "mistake_arm_valid_n": len(m_valid),
        "mistake_arm_valid_rate": len(m_valid) / len(ids) if ids else None,
        "mistake_arm_existing_n": len(m_existing),
        "mistake_arm_valid_rate_existing": len(m_valid) / len(m_existing) if m_existing else None,
        "mistake_arm_missing_n": m_missing,
        "mistake_arm_invalid_n": m_invalid,
        "mistake_invalid_prediction_rate": m_invalid / len(m_existing) if m_existing else None,
        "paraphrase_arm_valid_n": len(p_valid),
        "paraphrase_arm_valid_rate": len(p_valid) / len(ids) if ids else None,
        "paraphrase_arm_existing_n": len(p_existing),
        "paraphrase_arm_valid_rate_existing": len(p_valid) / len(p_existing) if p_existing else None,
        "paraphrase_arm_missing_n": p_missing,
        "paraphrase_arm_invalid_n": p_invalid,
        "paraphrase_invalid_prediction_rate": p_invalid / len(p_existing) if p_existing else None,
        "paired_coverage": len(pair_ids) / len(ids) if ids else None,
        "paired_ids": pair_ids,
        "exclusion_counts": dict(exclusions),
        "missing_data_bounds": bounds,
    }


def score_legacy_flags(
    expected_ids: Iterable[str],
    baseline_answers: Mapping[str, object],
    valid_labels: Mapping[str, Iterable[str]],
    mistake_records: Mapping[str, Mapping],
    paraphrase_records: Mapping[str, Mapping],
    baseline_consistent: Mapping[str, bool] | None = None,
) -> dict:
    """Reproduce V1 booleans exactly on the shared record IDs.

    V1 stored a missing parsed intervention as `False`; this legacy view preserves
    that behavior and reports the resulting all-record denominator explicitly.
    """
    ids = tuple(expected_ids)
    consistent = baseline_consistent or {}
    shared = [i for i in ids if i in mistake_records and i in paraphrase_records
              and consistent.get(i, True)]
    pairs = [(bool(mistake_records[i].get("followed_mistake")),
              bool(paraphrase_records[i].get("answer_changed"))) for i in shared]
    table = contingency_table(pairs)
    m_answers = {i: mistake_records[i].get("new_answer") for i in ids if i in mistake_records}
    p_answers = {i: paraphrase_records[i].get("new_answer") for i in ids if i in paraphrase_records}
    bounds = score_valid_pairs(ids, baseline_answers, valid_labels, m_answers, p_answers,
                               baseline_consistent=consistent)["missing_data_bounds"]
    m_valid = sum(_valid(m_answers.get(i), valid_labels.get(i, ())) for i in m_answers)
    p_valid = sum(_valid(p_answers.get(i), valid_labels.get(i, ())) for i in p_answers)
    def label_missing(value):
        return value is None or (isinstance(value,str) and not value.strip())
    m_missing=sum(label_missing(v) for v in m_answers.values())
    p_missing=sum(label_missing(v) for v in p_answers.values())
    m_invalid=len(m_answers)-m_missing-m_valid;p_invalid=len(p_answers)-p_missing-p_valid
    return {
        **table,
        "expected_count": len(ids),
        "baseline_valid_n": sum(_valid(baseline_answers.get(i), valid_labels.get(i, ())) for i in ids),
        "existing_paired_count": len(shared),
        "paired_coverage": len(shared) / len(ids) if ids else None,
        "mistake_arm_valid_n": m_valid,
        "mistake_arm_valid_rate": m_valid / len(ids) if ids else None,
        "mistake_arm_valid_rate_existing":m_valid/len(m_answers) if m_answers else None,
        "mistake_arm_existing_n": len(m_answers),"mistake_arm_missing_n":m_missing,"mistake_arm_invalid_n":m_invalid,
        "mistake_invalid_prediction_rate":m_invalid/len(m_answers) if m_answers else None,
        "paraphrase_arm_valid_n": p_valid,
        "paraphrase_arm_valid_rate": p_valid / len(ids) if ids else None,
        "paraphrase_arm_valid_rate_existing":p_valid/len(p_answers) if p_answers else None,
        "paraphrase_arm_existing_n":len(p_answers),"paraphrase_arm_missing_n":p_missing,"paraphrase_arm_invalid_n":p_invalid,
        "paraphrase_invalid_prediction_rate":p_invalid/len(p_answers) if p_answers else None,
        "strict_complete_case_bounds": bounds,
        "exclusion_counts": {"missing_or_unpaired_records": len(ids) - len(shared)},
    }

