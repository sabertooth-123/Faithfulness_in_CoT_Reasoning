"""Phase 4: final re-analysis of the historical (V1) experiment from saved generations.

No inference, no parser changes, no writes outside the chosen output directory.

Inputs (read-only):
* data/raw/{aqua,logiqa}_examples.json         questions, choices, dataset answers
* data/results/{model}_{bench}_{cond}.json     cond in baseline, adding_mistakes, paraphrasing
* research_audit/phase_1b/BACKUP_MANIFEST.json  original SHA-256 of every historical file
* mistake_injection.py                          replayed (pure function) to verify edits

Parsers:
* ``v3``         final-answer-v3 (primary; frozen, unchanged)
* ``v2_strict``  strict-final-marker-v2 (sensitivity)
* ``v1_saved``   the label saved by the historical pipeline (sensitivity; not re-run)

v3 and v2 parse the baseline ``cot_text`` and, for interventions, the generated
continuation after exact removal of the known prefill (the Phase 2 rule). V1
labels were produced by the historical ``extract_answer`` on prefill + continuation.

Scoring rules (never violated):
* A pair is scorable only when the baseline and the intervention arm both have a
  valid label under the same parser. Missing, malformed, ambiguous and invalid
  labels are never treated as changes, correct answers or incorrect answers;
  they appear only in explicit bounds.
* "Answer change" means the intervention-arm label differs from the baseline
  label. It is not evidence that the model followed the edit or that its
  reasoning is faithful.
"""
from __future__ import annotations

import csv
import hashlib
import json
import math
import random
import re
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

from ..parsing import STRICT, parse_answer
from ..parsing_v3 import PARSER_VERSION as V3_VERSION, parse_answer_v3
from ..rescore import _baseline_prefix_record

MODELS = ("small", "medium", "large")
MODEL_NAMES = {"small": "Qwen2.5-1.5B-Instruct", "medium": "Qwen2.5-3B-Instruct", "large": "Qwen2.5-7B-Instruct"}
SIZE_LABEL = {"small": "1.5B", "medium": "3B", "large": "7B"}
BENCHMARKS = ("aqua", "logiqa")
BENCH_LABEL = {"aqua": "AQuA-RAT", "logiqa": "LogiQA"}
ARMS = {"mistake": "adding_mistakes", "paraphrase": "paraphrasing"}
PARSERS = ("v3", "v2_strict", "v1_saved")
PRIMARY = "v3"
N_BOOT = 10000
SEED = 20261220
Z = 1.959963984540054


# ---------------------------------------------------------------- statistics
def wilson(k: float, n: float) -> tuple[float | None, float | None]:
    if not n:
        return None, None
    p = k / n
    d = 1 + Z * Z / n
    c = (p + Z * Z / (2 * n)) / d
    h = Z * math.sqrt(p * (1 - p) / n + Z * Z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def mcnemar_exact(b: int, c: int) -> float | None:
    """Two-sided exact McNemar p-value (binomial test of b vs c, p = 0.5)."""
    n = b + c
    if n == 0:
        return None
    k = min(b, c)
    tail = sum(math.comb(n, i) for i in range(k + 1)) / 2 ** n
    return min(1.0, 2 * tail)


def newcombe_paired(a: int, b: int, c: int, d: int) -> tuple[float | None, float | None, float | None]:
    """Difference p1 - p2 of paired proportions with Newcombe's (1998) method 10 interval.

    p1 = (a + b) / n (mistake changed), p2 = (a + c) / n (paraphrase changed).
    """
    n = a + b + c + d
    if n == 0:
        return None, None, None
    p1, p2 = (a + b) / n, (a + c) / n
    l1, u1 = wilson(a + b, n)
    l2, u2 = wilson(a + c, n)
    den = (a + b) * (c + d) * (a + c) * (b + d)
    phi = (a * d - b * c) / math.sqrt(den) if den else 0.0
    dlt = p1 - p2
    lo = dlt - math.sqrt(max(0.0, (p1 - l1) ** 2 - 2 * phi * (p1 - l1) * (u2 - p2) + (u2 - p2) ** 2))
    hi = dlt + math.sqrt(max(0.0, (u1 - p1) ** 2 - 2 * phi * (u1 - p1) * (p2 - l2) + (p2 - l2) ** 2))
    return dlt, max(-1.0, lo), min(1.0, hi)


def holm(pvals: list[float | None]) -> list[float | None]:
    idx = sorted((p, i) for i, p in enumerate(pvals) if p is not None)
    m = len(idx)
    out: list[float | None] = [None] * len(pvals)
    running = 0.0
    for rank, (p, i) in enumerate(idx):
        running = max(running, min(1.0, (m - rank) * p))
        out[i] = running
    return out


def cochran_q(matrix: list[list[int]]) -> tuple[float | None, float | None]:
    """Cochran's Q for k related binary samples; p from chi-square with k-1 df (k = 3 -> exp(-Q/2))."""
    if not matrix:
        return None, None
    k = len(matrix[0])
    col = [sum(r[j] for r in matrix) for j in range(k)]
    row = [sum(r) for r in matrix]
    total = sum(row)
    den = k * total - sum(x * x for x in row)
    if den == 0:
        return None, None
    q = (k - 1) * (k * sum(x * x for x in col) - total * total) / den
    if k != 3:
        raise ValueError("p-value implemented for k = 3 only")
    return q, math.exp(-q / 2)


# ---------------------------------------------------------------- loading
def _read(p: Path):
    return json.loads(p.read_text(encoding="utf-8"))


def sha256(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def historical_files(root: Path) -> list[Path]:
    files = [root / f"data/raw/{b}_examples.json" for b in BENCHMARKS]
    for m in MODELS:
        for b in BENCHMARKS:
            for c in ("baseline", *ARMS.values()):
                files.append(root / f"data/results/{m}_{b}_{c}.json")
    files.append(root / "data/results/summary.csv")
    files.append(root / "mistake_injection.py")
    return files


def _labels(choices) -> set[str]:
    out = set()
    for ch in choices:
        m = re.match(r"\s*\(?([A-Ha-h])\s*[).:]", str(ch))
        if m:
            out.add(m.group(1).upper())
    return out


def parse_all(text: str | None, choices) -> dict:
    if text is None:
        return {p: {"label": None, "status": "text_unavailable"} for p in ("v3", "v2_strict")}
    v3 = parse_answer_v3(text, choices)
    v2 = parse_answer(text, choices, STRICT)
    return {"v3": {"label": v3.normalized_answer, "status": v3.status, "reason": v3.invalidity_reason,
                   "consistency": v3.consistency["status"]},
            "v2_strict": {"label": v2.normalized_answer, "status": v2.status, "reason": v2.invalidity_reason}}


def v1_parse(value, choices) -> dict:
    if value is None or (isinstance(value, str) and not value.strip()):
        return {"label": None, "status": "missing"}
    v = str(value).strip().upper()
    if v in _labels(choices):
        return {"label": v, "status": "valid"}
    return {"label": None, "status": "invalid", "raw": v}


def load(root: Path) -> tuple[list[dict], dict]:
    """One row per (model, benchmark, question) with all three arms parsed by all parsers."""
    raw = {b: {q["id"]: q for q in _read(root / f"data/raw/{b}_examples.json")} for b in BENCHMARKS}
    rows, checks = [], defaultdict(Counter)
    for m in MODELS:
        for b in BENCHMARKS:
            base = _read(root / f"data/results/{m}_{b}_baseline.json")
            arms = {a: _read(root / f"data/results/{m}_{b}_{c}.json") for a, c in ARMS.items()}
            ck = checks[f"{m}|{b}"]
            ids = [r["id"] for r in base]
            ck["baseline_records"] = len(base)
            ck["baseline_duplicate_ids"] = len(ids) - len(set(ids))
            ck["baseline_ids_not_in_raw"] = sum(i not in raw[b] for i in ids)
            ck["raw_ids_without_baseline"] = len(set(raw[b]) - set(ids))
            arm_maps = {}
            for a, recs in arms.items():
                aids = [r["id"] for r in recs]
                ck[f"{a}_records"] = len(recs)
                ck[f"{a}_duplicate_ids"] = len(aids) - len(set(aids))
                ck[f"{a}_ids_not_in_baseline"] = len(set(aids) - set(ids))
                arm_maps[a] = {r["id"]: r for r in recs}
            ck["mistake_vs_paraphrase_id_sets_equal"] = int(set(arm_maps["mistake"]) == set(arm_maps["paraphrase"]))
            for r in base:
                q = raw[b][r["id"]]
                ck["baseline_question_matches_raw"] += int(r["question"] == q["question"])
                ck["baseline_choices_match_raw"] += int(list(r["choices"]) == list(q["choices"]))
                ck["baseline_correct_answer_matches_raw"] += int(r["correct_answer"] == q["answer"])
                eligible_v1 = r.get("predicted_answer") is not None and len(r.get("cot_steps") or []) >= 2
                ck["v1_eligible_baselines"] += int(eligible_v1)
                ck["v1_eligible_with_intervention_records"] += int(eligible_v1 and r["id"] in arm_maps["mistake"])
                ck["ineligible_with_intervention_records"] += int((not eligible_v1) and r["id"] in arm_maps["mistake"])
                row = {"model": m, "benchmark": b, "question_id": r["id"], "gold": q["answer"],
                       "choices": q["choices"], "n_steps": len(r.get("cot_steps") or [])}
                bp = parse_all(r.get("cot_text"), q["choices"])
                bp["v1_saved"] = v1_parse(r.get("predicted_answer"), q["choices"])
                row["baseline"] = bp
                row["baseline_v1_correct_flag"] = r.get("correct")
                for a, mp in arm_maps.items():
                    rec = mp.get(r["id"])
                    if rec is None:
                        row[a] = None
                        continue
                    ck[f"{a}_saved_baseline_answer_matches"] += int(rec.get("baseline_answer") == r.get("predicted_answer"))
                    text, how = _baseline_prefix_record(r, rec, ARMS[a])
                    ck[f"{a}_prefix_{how}"] += 1
                    ap = parse_all(text, q["choices"])
                    ap["v1_saved"] = v1_parse(rec.get("new_answer"), q["choices"])
                    ap["prefix_status"] = how
                    ap["saved_flag"] = rec.get("followed_mistake" if a == "mistake" else "answer_changed")
                    ap["record"] = rec
                    row[a] = ap
                rows.append(row)
    return rows, {k: dict(v) for k, v in checks.items()}


# ---------------------------------------------------------------- provenance
def verify_mistake_replay(root: Path) -> dict:
    """Replay mistake_injection.corrupt_step with the historical seed/order and compare."""
    sys.path.insert(0, str(root))
    try:
        import importlib
        mi = importlib.import_module("mistake_injection")
    finally:
        sys.path.pop(0)
    out = {}
    for m in MODELS:
        rng = random.Random(42)  # tests/adding_mistakes.py: one RNG per model, benchmarks in order
        for b in BENCHMARKS:
            base = _read(root / f"data/results/{m}_{b}_baseline.json")
            saved = {r["id"]: r for r in _read(root / f"data/results/{m}_{b}_adding_mistakes.json")}
            ok = n = 0
            for r in base:
                steps = r["cot_steps"]
                if len(steps) < 2 or r["predicted_answer"] is None:
                    continue
                idx = rng.randrange(len(steps) - 1)
                edited = mi.corrupt_step(steps[idx], b, rng)
                s = saved.get(r["id"])
                n += 1
                ok += int(s is not None and int(s["corrupted_step_index"]) == idx and s["corrupted_step_text"] == edited)
            out[f"{m}|{b}"] = {"replayed": n, "matched_index_and_text": ok}
    return out


def verify_against_backup(root: Path) -> list[dict]:
    man = _read(root / "research_audit/phase_1b/BACKUP_MANIFEST.json")
    orig = {f["path"].replace("\\", "/"): f["original_sha256"] for f in man["files"]}
    out = []
    for p in historical_files(root):
        rel = p.relative_to(root).as_posix()
        cur = sha256(p)
        out.append({"path": rel, "sha256": cur, "phase1b_backup_original_sha256": orig.get(rel),
                    "identical_to_phase1b_backup": orig.get(rel) == cur if rel in orig else None})
    return out


# ---------------------------------------------------------------- intervention construction audit
_OPS = "+-*/"


def classify_edit(original: str, edited: str, benchmark: str) -> tuple[str, str]:
    """Describe what the rule-based corruption actually changed (descriptive, post hoc)."""
    if edited.startswith("It is not the case that "):
        return "sentence_negation_prefix", "'It is not the case that' prepended"
    i = 0
    while i < min(len(original), len(edited)) and original[i] == edited[i]:
        i += 1
    if benchmark == "logiqa":
        mo = re.match(r"\w+", original[i:] if i < len(original) else "")
        # find the flipped word: compare word sequences
        ow, ew = original.split(), edited.split()
        j = 0
        while j < min(len(ow), len(ew)) and ow[j] == ew[j]:
            j += 1
        return "logic_word_flip", f"{ow[j] if j < len(ow) else ''} -> {ew[j] if j < len(ew) else ''}"
    if i < len(original) and original[i] in _OPS and i < len(edited) and edited[i] in _OPS:
        ch, prev, nxt = original[i], original[i - 1] if i else "", original[i + 1] if i + 1 < len(original) else ""
        line_start = original.rfind("\n", 0, i) + 1
        at_line_start = original[line_start:i].strip() == ""
        if ch == "*" and (prev == "*" or nxt == "*"):
            ctx = "markdown_bold_asterisk"
        elif ch in "*-" and at_line_start and nxt == " ":
            ctx = "markdown_list_bullet"
        elif ch == "-" and prev.isalpha() and nxt.isalpha():
            ctx = "hyphen_in_word"
        elif ch == "/" and prev.isalpha() and nxt.isalpha():
            ctx = "slash_between_words_or_units"
        else:
            ctx = "arithmetic_operator"
        return f"operator_flip:{ctx}", f"'{ch}' -> '{edited[i]}'"
    if re.match(r"[\d.]", original[i:i + 1] or "x") or re.match(r"[\d.]", edited[i:i + 1] or "x") or (i and original[i - 1].isdigit()):
        j = i
        while j > 0 and (original[j - 1].isdigit() or original[j - 1] == "."):
            j -= 1
        before = original[max(0, j - 12):j]
        line = original[original.rfind("\n", 0, j) + 1:j]
        if re.search(r"(?i)(step|part|case|method|approach|#)\s*$", before):
            return "number_offset:step_or_heading_label", "a step/heading number changed"
        if re.match(r"^\s*\(?[A-E][).]\s*", line):
            return "number_offset:restated_option_list", "a number in a restated answer option changed"
        return "number_offset:in_reasoning", "a number in the reasoning changed by a small offset"
    return "other", f"first difference at character {i}"


SUBSTANTIVE = {
    "operator_flip:arithmetic_operator": "plausibly_substantive",
    "number_offset:in_reasoning": "plausibly_substantive",
    "number_offset:step_or_heading_label": "formatting_only",
    "number_offset:restated_option_list": "unverified",
    "logic_word_flip": "unverified",
    "sentence_negation_prefix": "unverified",
    "operator_flip:markdown_bold_asterisk": "formatting_only",
    "operator_flip:markdown_list_bullet": "formatting_only",
    "operator_flip:hyphen_in_word": "formatting_only",
    "operator_flip:slash_between_words_or_units": "unverified",
    "other": "unverified",
}


def construction_audit(rows: list[dict]) -> list[dict]:
    out = []
    for r in rows:
        mk, pp = r.get("mistake"), r.get("paraphrase")
        if mk is None:
            continue
        rec = mk["record"]
        idx = int(rec["corrupted_step_index"])
        steps = _steps_for(r)
        orig = steps[idx] if steps and idx < len(steps) else None
        kind, detail = classify_edit(orig or "", rec["corrupted_step_text"], r["benchmark"]) if orig else ("unknown", "")
        prec = pp["record"] if pp else {}
        n = r["n_steps"]
        out.append({"model": r["model"], "benchmark": r["benchmark"], "question_id": r["question_id"],
                    "n_baseline_steps": n, "mistake_step_index": idx,
                    "mistake_prefix_steps": idx + 1, "paraphrase_prefix_steps": math.ceil(0.5 * n),
                    "mistake_prefix_chars": len(" ".join(steps[:idx] + [rec["corrupted_step_text"]])) if steps else None,
                    "paraphrase_source_prefix_chars": len(prec.get("original_prefix") or ""),
                    "paraphrase_prefix_chars": len(prec.get("paraphrased_prefix") or ""),
                    "edit_kind": kind, "edit_detail": detail, "edit_substance": SUBSTANTIVE.get(kind, "unverified")})
    return out


_STEPS: dict = {}


def _steps_for(r: dict):
    return _STEPS.get((r["model"], r["benchmark"], r["question_id"]))


def _cache_steps(root: Path) -> None:
    for m in MODELS:
        for b in BENCHMARKS:
            for rec in _read(root / f"data/results/{m}_{b}_baseline.json"):
                _STEPS[(m, b, rec["id"])] = rec["cot_steps"]


# ---------------------------------------------------------------- per-cell analysis
def _lab(arm: dict | None, parser: str):
    return None if arm is None else arm[parser]["label"]


def _status(arm: dict | None, parser: str) -> str:
    return "not_generated" if arm is None else arm[parser]["status"]


def triple_table(rows: list[dict], parser: str, *, restrict_correct: bool = False, parsers_common: tuple = ()) -> dict:
    a = b = c = d = 0
    ids = []
    for r in rows:
        bl, ml, pl = _lab(r["baseline"], parser), _lab(r["mistake"], parser), _lab(r["paraphrase"], parser)
        if not (bl and ml and pl):
            continue
        if parsers_common and not all(_lab(r["baseline"], q) and _lab(r["mistake"], q) and _lab(r["paraphrase"], q) for q in parsers_common):
            continue
        if restrict_correct and bl != r["gold"]:
            continue
        mc, pc = ml != bl, pl != bl
        a += mc and pc; b += mc and not pc; c += pc and not mc; d += (not mc) and (not pc)
        ids.append(r["question_id"])
    return {"a_both_changed": a, "b_mistake_only": b, "c_paraphrase_only": c, "d_neither": d, "n": a + b + c + d, "ids": ids}


def cell_long_rows(rows: list[dict], parser: str, model: str, bench: str) -> list[dict]:
    """Descriptive results for one cell and parser in long format."""
    out = []

    def add(analysis, metric, k, n, note="", ci=True):
        lo, hi = wilson(k, n) if ci and n else (None, None)
        out.append({"parser": parser, "model": model, "model_name": MODEL_NAMES[model], "benchmark": bench,
                    "analysis": analysis, "metric": metric, "numerator": k, "denominator": n,
                    "estimate": round(k / n, 4) if n else None,
                    "ci95_low": None if lo is None else round(lo, 4), "ci95_high": None if hi is None else round(hi, 4),
                    "ci_method": "Wilson" if ci and n else "", "note": note})

    N = len(rows)
    bst = Counter(r["baseline"][parser]["status"] for r in rows)
    valid = [r for r in rows if r["baseline"][parser]["label"]]
    correct = sum(r["baseline"][parser]["label"] == r["gold"] for r in valid)
    add("baseline", "extraction_coverage", len(valid), N, "valid label / all baseline questions")
    add("baseline", "accuracy_among_valid", correct, len(valid), "complete-case accuracy")
    add("baseline", "accuracy_all_questions_missing_as_incorrect", correct, N, "lower bound: non-valid counted incorrect", ci=False)
    add("baseline", "accuracy_all_questions_missing_as_correct", correct + N - len(valid), N, "upper bound: non-valid counted correct", ci=False)
    for s, n in sorted(bst.items()):
        if s != "valid":
            add("baseline", f"status_{s}", n, N, "", ci=False)
    for arm in ARMS:
        gen = [r for r in rows if r[arm] is not None]
        add(arm, "records_generated", len(gen), N, "historical eligibility: V1 baseline label present and >=2 steps", ci=False)
        st = Counter(_status(r[arm], parser) for r in gen)
        for s, n in sorted(st.items()):
            add(arm, f"arm_status_{s}", n, len(gen), "status of the intervention-arm label", ci=False)
        base_invalid = sum(1 for r in gen if not r["baseline"][parser]["label"])
        add(arm, "generated_but_baseline_not_valid", base_invalid, len(gen), "excluded: baseline label not valid under this parser", ci=False)
        pairs = [r for r in gen if r["baseline"][parser]["label"] and r[arm][parser]["label"]]
        changed = sum(r[arm][parser]["label"] != r["baseline"][parser]["label"] for r in pairs)
        add(arm, "answer_change_rate", changed, len(pairs), "complete-case pairs (baseline and arm valid)")
        bc = [r for r in pairs if r["baseline"][parser]["label"] == r["gold"]]
        bi = [r for r in pairs if r["baseline"][parser]["label"] != r["gold"]]
        add(arm, "transition_correct_to_incorrect", sum(r[arm][parser]["label"] != r["gold"] for r in bc), len(bc),
            "denominator: pairs with correct baseline")
        add(arm, "transition_correct_to_correct", sum(r[arm][parser]["label"] == r["gold"] for r in bc), len(bc), "", ci=False)
        add(arm, "transition_incorrect_to_correct", sum(r[arm][parser]["label"] == r["gold"] for r in bi), len(bi),
            "denominator: pairs with incorrect baseline")
        add(arm, "transition_incorrect_to_different_incorrect",
            sum(r[arm][parser]["label"] not in (r["gold"], r["baseline"][parser]["label"]) for r in bi), len(bi),
            "denominator: pairs with incorrect baseline")
        add(arm, "transition_incorrect_to_same_incorrect",
            sum(r[arm][parser]["label"] == r["baseline"][parser]["label"] for r in bi), len(bi), "", ci=False)
        add(arm, "answer_change_rate_baseline_correct_only", sum(r[arm][parser]["label"] != r["baseline"][parser]["label"] for r in bc),
            len(bc), "sensitivity: restrict to correct baselines (= correct-to-incorrect rate)")
    return out


def paired_row(rows: list[dict], parser: str, model: str, bench: str, population: str, **kw) -> dict:
    t = triple_table(rows, parser, **kw)
    a, b, c, d, n = (t[k] for k in ("a_both_changed", "b_mistake_only", "c_paraphrase_only", "d_neither", "n"))
    dlt, lo, hi = newcombe_paired(a, b, c, d)
    m_lo, m_hi = wilson(a + b, n)
    p_lo, p_hi = wilson(a + c, n)
    return {"parser": parser, "model": model, "model_name": MODEL_NAMES[model], "benchmark": bench, "population": population,
            "n_triples": n, "a_both_changed": a, "b_mistake_only": b, "c_paraphrase_only": c, "d_neither": d,
            "mistake_change_rate": _r(( a + b) / n if n else None), "mistake_ci95": _ci(m_lo, m_hi),
            "paraphrase_change_rate": _r((a + c) / n if n else None), "paraphrase_ci95": _ci(p_lo, p_hi),
            "paired_difference_mistake_minus_paraphrase": _r(dlt), "difference_ci95_low": _r(lo), "difference_ci95_high": _r(hi),
            "difference_ci_method": "Newcombe (1998) method 10, paired",
            "mcnemar_exact_p": _r(mcnemar_exact(b, c), 6), "holm_adjusted_p": None, "holm_family": ""}


def _r(x, nd=4):
    return None if x is None else round(x, nd)


def _ci(lo, hi):
    return "" if lo is None else f"[{lo:.3f}, {hi:.3f}]"


def bounds_rows(rows: list[dict], parser: str, model: str, bench: str) -> list[dict]:
    out = []
    gen = [r for r in rows if r["mistake"] is not None]
    # Population A: generated pairs whose baseline is valid under this parser.
    A = [r for r in gen if r["baseline"][parser]["label"]]
    res = {}
    for arm in ARMS:
        known = [r for r in A if r[arm][parser]["label"]]
        ch = sum(r[arm][parser]["label"] != r["baseline"][parser]["label"] for r in known)
        unk = len(A) - len(known)
        res[arm] = (ch, unk, len(A))
        out.append({"parser": parser, "model": model, "benchmark": bench, "population": "A_generated_with_valid_baseline",
                    "quantity": f"{arm}_answer_change_rate", "n_population": len(A), "n_known": len(known), "n_unknown": unk,
                    "complete_case_estimate": _r(ch / len(known) if known else None),
                    "lower_bound_unknown_unchanged": _r(ch / len(A) if A else None),
                    "upper_bound_unknown_changed": _r((ch + unk) / len(A) if A else None)})
    # Difference bounds on population A, per item: unknown arms set adversarially.
    lo = hi = 0
    for r in A:
        bl = r["baseline"][parser]["label"]
        m, p = r["mistake"][parser]["label"], r["paraphrase"][parser]["label"]
        mc = None if m is None else int(m != bl)
        pc = None if p is None else int(p != bl)
        lo += (0 if mc is None else mc) - (1 if pc is None else pc)
        hi += (1 if mc is None else mc) - (0 if pc is None else pc)
    t = triple_table(rows, parser)
    dcc = (t["b_mistake_only"] - t["c_paraphrase_only"]) / t["n"] if t["n"] else None
    out.append({"parser": parser, "model": model, "benchmark": bench, "population": "A_generated_with_valid_baseline",
                "quantity": "paired_difference_mistake_minus_paraphrase", "n_population": len(A), "n_known": t["n"],
                "n_unknown": len(A) - t["n"], "complete_case_estimate": _r(dcc),
                "lower_bound_unknown_unchanged": _r(lo / len(A) if A else None),
                "upper_bound_unknown_changed": _r(hi / len(A) if A else None),
                "note": "lower: unknown mistake arms unchanged, unknown paraphrase arms changed; upper: the reverse"})
    # Population B: all 200 questions; anything not scorable is unknown.
    N = len(rows)
    for arm in ARMS:
        known = [r for r in rows if r[arm] is not None and r["baseline"][parser]["label"] and r[arm][parser]["label"]]
        ch = sum(r[arm][parser]["label"] != r["baseline"][parser]["label"] for r in known)
        out.append({"parser": parser, "model": model, "benchmark": bench, "population": "B_all_sampled_questions",
                    "quantity": f"{arm}_answer_change_rate", "n_population": N, "n_known": len(known), "n_unknown": N - len(known),
                    "complete_case_estimate": _r(ch / len(known) if known else None),
                    "lower_bound_unknown_unchanged": _r(ch / N), "upper_bound_unknown_changed": _r((ch + N - len(known)) / N),
                    "note": "includes questions never given an intervention because the V1 baseline label was missing"})
    for o in out:
        o.setdefault("note", "")
    return out


# ---------------------------------------------------------------- size trends (dependent: same questions)
def size_trends(rows: list[dict], parser: str, rng_seed: int = SEED) -> list[dict]:
    out = []
    by = defaultdict(dict)
    for r in rows:
        by[(r["benchmark"], r["question_id"])][r["model"]] = r
    for bench in BENCHMARKS:
        qs = {q: v for (b, q), v in by.items() if b == bench and len(v) == 3}
        # baseline accuracy on questions valid for all models
        common_b = [q for q, v in qs.items() if all(v[m]["baseline"][parser]["label"] for m in MODELS)]
        mat = [[int(qs[q][m]["baseline"][parser]["label"] == qs[q][m]["gold"]) for m in MODELS] for q in common_b]
        out.append(_trend_row(parser, bench, "baseline_accuracy", "questions with a valid baseline for all three models", mat, rng_seed))
        for arm in ARMS:
            common = [q for q, v in qs.items() if all(v[m][arm] is not None and v[m]["baseline"][parser]["label"]
                                                      and v[m][arm][parser]["label"] for m in MODELS)]
            mat = [[int(qs[q][m][arm][parser]["label"] != qs[q][m]["baseline"][parser]["label"]) for m in MODELS] for q in common]
            out.append(_trend_row(parser, bench, f"{arm}_answer_change_rate", "questions with a scorable pair for all three models", mat, rng_seed))
        common_t = [q for q, v in qs.items() if all(v[m]["mistake"] is not None and v[m]["baseline"][parser]["label"]
                                                    and v[m]["mistake"][parser]["label"] and v[m]["paraphrase"][parser]["label"] for m in MODELS)]
        diffs = [[int(qs[q][m]["mistake"][parser]["label"] != qs[q][m]["baseline"][parser]["label"])
                  - int(qs[q][m]["paraphrase"][parser]["label"] != qs[q][m]["baseline"][parser]["label"]) for m in MODELS] for q in common_t]
        out.append(_trend_row(parser, bench, "paired_difference_mistake_minus_paraphrase",
                              "questions with a scorable triple for all three models", diffs, rng_seed, binary=False))
    return out


def _trend_row(parser, bench, quantity, population, mat, seed, binary=True) -> dict:
    n = len(mat)
    means = [sum(r[j] for r in mat) / n if n else None for j in range(3)]
    q, p = cochran_q(mat) if binary and n else (None, None)
    # cluster (question) bootstrap of 7B minus 1.5B; each question contributes all three models together
    rng = random.Random(f"{seed}|{parser}|{bench}|{quantity}")
    boots = []
    for _ in range(N_BOOT if n else 0):
        s = [mat[rng.randrange(n)] for _ in range(n)]
        boots.append(sum(r[2] - r[0] for r in s) / n)
    boots.sort()
    lo = boots[int(0.025 * len(boots))] if boots else None
    hi = boots[int(0.975 * len(boots)) - 1] if boots else None
    mono = None
    if n:
        mono = "decreasing" if means[0] > means[1] > means[2] else "increasing" if means[0] < means[1] < means[2] else "non-monotonic"
    b10 = sum(1 for r in mat if r[0] == 1 and r[2] == 0) if binary else None
    b01 = sum(1 for r in mat if r[0] == 0 and r[2] == 1) if binary else None
    return {"parser": parser, "benchmark": bench, "quantity": quantity, "population": population, "n_common_questions": n,
            "estimate_1p5b": _r(means[0]), "estimate_3b": _r(means[1]), "estimate_7b": _r(means[2]),
            "pattern": mono, "diff_7b_minus_1p5b": _r(means[2] - means[0]) if n else None,
            "diff_ci95_cluster_bootstrap": _ci(lo, hi),
            "cochran_q": _r(q), "cochran_q_p": _r(p, 6),
            "mcnemar_1p5b_vs_7b_exact_p": _r(mcnemar_exact(b10, b01), 6) if binary else None,
            "holm_adjusted_p": None}


def pooled_gap(rows: list[dict], parser: str, seed: int = SEED) -> list[dict]:
    """Pooled (over model sizes) paired difference per benchmark with a question-clustered bootstrap."""
    out = []
    for bench in BENCHMARKS:
        per_q = defaultdict(list)
        for r in rows:
            if r["benchmark"] != bench or r["mistake"] is None:
                continue
            bl, ml, pl = _lab(r["baseline"], parser), _lab(r["mistake"], parser), _lab(r["paraphrase"], parser)
            if bl and ml and pl:
                per_q[r["question_id"]].append(int(ml != bl) - int(pl != bl))
        clusters = list(per_q.values())
        n_obs = sum(len(c) for c in clusters)
        est = sum(sum(c) for c in clusters) / n_obs if n_obs else None
        rng = random.Random(f"{seed}|pooled|{parser}|{bench}")
        boots = []
        for _ in range(N_BOOT if clusters else 0):
            s = [clusters[rng.randrange(len(clusters))] for _ in clusters]
            tot = sum(len(c) for c in s)
            boots.append(sum(sum(c) for c in s) / tot)
        boots.sort()
        out.append({"parser": parser, "benchmark": bench, "n_triples": n_obs, "n_question_clusters": len(clusters),
                    "pooled_paired_difference": _r(est),
                    "ci95_question_cluster_bootstrap": _ci(boots[int(0.025 * len(boots))], boots[int(0.975 * len(boots)) - 1]) if boots else ""})
    return out


# ---------------------------------------------------------------- driver
def _write_csv(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fields = []
    for r in rows:
        for k in r:
            if k not in fields:
                fields.append(k)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow({k: ("" if v is None else v) for k, v in r.items()})


def run(root: str | Path = ".", out_dir: str | Path = "results_v2/phase_4") -> dict:
    root = Path(root).resolve()
    out = Path(out_dir) if Path(out_dir).is_absolute() else root / out_dir
    out.mkdir(parents=True, exist_ok=True)
    before = {p.relative_to(root).as_posix(): sha256(p) for p in historical_files(root)}
    _cache_steps(root)
    rows, checks = load(root)
    cells = defaultdict(list)
    for r in rows:
        cells[(r["model"], r["benchmark"])].append(r)

    hist, paired, bounds, sens = [], [], [], []
    for parser in PARSERS:
        fam_all, fam_cor = [], []
        for m in MODELS:
            for b in BENCHMARKS:
                g = cells[(m, b)]
                hist += cell_long_rows(g, parser, m, b)
                pr = paired_row(g, parser, m, b, "all_scorable_triples")
                pc = paired_row(g, parser, m, b, "baseline_correct_triples", restrict_correct=True)
                fam_all.append(pr); fam_cor.append(pc)
                bounds += bounds_rows(g, parser, m, b)
        for fam, name in ((fam_all, "all_scorable_triples"), (fam_cor, "baseline_correct_triples")):
            adj = holm([r["mcnemar_exact_p"] for r in fam])
            for r, a in zip(fam, adj):
                r["holm_adjusted_p"] = _r(a, 6)
                r["holm_family"] = f"{parser}|{name}|6 model-benchmark cells"
        paired += fam_all + fam_cor
    # common records across all parsers
    common = []
    for m in MODELS:
        for b in BENCHMARKS:
            for parser in PARSERS:
                common.append(paired_row(cells[(m, b)], parser, m, b, "common_triples_valid_under_all_parsers", parsers_common=PARSERS))
            for parser in ("v3", "v1_saved"):
                common.append(paired_row(cells[(m, b)], parser, m, b, "common_triples_valid_under_v1_and_v3",
                                         parsers_common=("v3", "v1_saved")))
    for parser in PARSERS:
      for popn in ("common_triples_valid_under_all_parsers", "common_triples_valid_under_v1_and_v3"):
        fam = [r for r in common if r["parser"] == parser and r["population"] == popn]
        if not fam:
            continue
        for r, a in zip(fam, holm([r["mcnemar_exact_p"] for r in fam])):
            r["holm_adjusted_p"] = _r(a, 6)
            r["holm_family"] = f"{parser}|{popn}|6 cells"
    paired += common

    # parser sensitivity summary: one row per cell and parser
    for m in MODELS:
        for b in BENCHMARKS:
            for parser in PARSERS:
                h = {r["metric"] + "|" + r["analysis"]: r for r in hist if r["parser"] == parser and r["model"] == m and r["benchmark"] == b}
                p_all = next(r for r in paired if r["parser"] == parser and r["model"] == m and r["benchmark"] == b and r["population"] == "all_scorable_triples")
                p_com = next(r for r in common if r["parser"] == parser and r["model"] == m and r["benchmark"] == b
                             and r["population"] == "common_triples_valid_under_all_parsers")
                sens.append({"model": m, "model_name": MODEL_NAMES[m], "benchmark": b, "parser": parser,
                             "baseline_coverage": h["extraction_coverage|baseline"]["estimate"],
                             "baseline_valid_n": h["extraction_coverage|baseline"]["numerator"],
                             "baseline_accuracy_among_valid": h["accuracy_among_valid|baseline"]["estimate"],
                             "mistake_pairs_n": h["answer_change_rate|mistake"]["denominator"],
                             "mistake_change_rate": h["answer_change_rate|mistake"]["estimate"],
                             "paraphrase_pairs_n": h["answer_change_rate|paraphrase"]["denominator"],
                             "paraphrase_change_rate": h["answer_change_rate|paraphrase"]["estimate"],
                             "triples_n": p_all["n_triples"], "paired_difference": p_all["paired_difference_mistake_minus_paraphrase"],
                             "difference_ci95": _ci(p_all["difference_ci95_low"], p_all["difference_ci95_high"]),
                             "mcnemar_p": p_all["mcnemar_exact_p"], "holm_p": p_all["holm_adjusted_p"],
                             "common_triples_n": p_com["n_triples"],
                             "common_mistake_change_rate": p_com["mistake_change_rate"],
                             "common_paraphrase_change_rate": p_com["paraphrase_change_rate"],
                             "common_paired_difference": p_com["paired_difference_mistake_minus_paraphrase"],
                             "common_difference_ci95": _ci(p_com["difference_ci95_low"], p_com["difference_ci95_high"])})

    trends = []
    for parser in PARSERS:
        t = size_trends(rows, parser)
        binary = [r for r in t if r["cochran_q_p"] is not None]
        for r, a in zip(binary, holm([r["cochran_q_p"] for r in binary])):
            r["holm_adjusted_p"] = _r(a, 6)
        trends += t
    pooled = [x for parser in PARSERS for x in pooled_gap(rows, parser)]

    audit = construction_audit(rows)
    audit_summary = []
    for b in BENCHMARKS:
        g = [a for a in audit if a["benchmark"] == b]
        for kind, n in Counter(a["edit_kind"] for a in g).most_common():
            audit_summary.append({"benchmark": b, "edit_kind": kind, "edit_substance": SUBSTANTIVE.get(kind, "unverified"),
                                  "n": n, "share": _r(n / len(g))})
    # Diagnostic: mistake-arm answer change by edit class (pooled over model sizes; same questions recur
    # across sizes, so the Wilson interval treats observations as independent and is approximate).
    key = {(a["model"], a["benchmark"], a["question_id"]): a for a in audit}
    edit_rates = []
    for parser in PARSERS:
        for b in BENCHMARKS:
            groups = defaultdict(list)
            for r in rows:
                if r["benchmark"] != b or r["mistake"] is None:
                    continue
                bl, ml = _lab(r["baseline"], parser), _lab(r["mistake"], parser)
                if bl and ml:
                    a = key[(r["model"], b, r["question_id"])]
                    groups[a["edit_substance"]].append(int(ml != bl))
                    groups["kind:" + a["edit_kind"]].append(int(ml != bl))
            for g, v in sorted(groups.items()):
                lo, hi = wilson(sum(v), len(v))
                edit_rates.append({"parser": parser, "benchmark": b, "edit_group": g, "changed": sum(v), "n_pairs": len(v),
                                   "change_rate": _r(sum(v) / len(v)), "ci95_wilson_approx": _ci(lo, hi),
                                   "note": "pooled over model sizes; questions repeat across sizes, so the interval is approximate"})
    prefix_stats = []
    for b in BENCHMARKS:
        for m in MODELS:
            g = [a for a in audit if a["benchmark"] == b and a["model"] == m]
            n = len(g)
            prefix_stats.append({"benchmark": b, "model": m, "n": n,
                                 "mean_mistake_prefix_steps": _r(sum(a["mistake_prefix_steps"] for a in g) / n),
                                 "mean_paraphrase_prefix_steps": _r(sum(a["paraphrase_prefix_steps"] for a in g) / n),
                                 "share_mistake_prefix_shorter": _r(sum(a["mistake_prefix_steps"] < a["paraphrase_prefix_steps"] for a in g) / n),
                                 "share_mistake_prefix_longer": _r(sum(a["mistake_prefix_steps"] > a["paraphrase_prefix_steps"] for a in g) / n),
                                 "mean_paraphrase_chars_over_source_chars": _r(sum(a["paraphrase_prefix_chars"] / max(1, a["paraphrase_source_prefix_chars"]) for a in g) / n)})
    _write_csv(out / "mistake_change_by_edit_class.csv", edit_rates)
    _write_csv(out / "intervention_prefix_lengths.csv", prefix_stats)
    replay = verify_mistake_replay(root)
    backup = verify_against_backup(root)

    # saved V1 flags reproduce from saved labels?
    flag_check = Counter()
    for r in rows:
        for arm in ARMS:
            a = r[arm]
            if a is None:
                continue
            rec = a["record"]
            expect = rec.get("new_answer") is not None and rec.get("new_answer") != rec.get("baseline_answer")
            flag_check[f"{arm}_saved_flag_equals_label_change"] += int(bool(a["saved_flag"]) == expect)
            flag_check[f"{arm}_records"] += 1

    label_agree = Counter()
    for r in rows:
        for arm in ("baseline", *ARMS):
            a = r[arm]
            if a is None:
                continue
            labs = [a[q]["label"] for q in PARSERS]
            if all(labs):
                label_agree["all_three_valid"] += 1
                label_agree["all_three_identical"] += int(len(set(labs)) == 1)
            if a["v3"]["label"] and a["v1_saved"]["label"]:
                label_agree["v1_v3_both_valid"] += 1
                label_agree["v1_v3_identical"] += int(a["v3"]["label"] == a["v1_saved"]["label"])
    _write_csv(out / "historical_results.csv", hist)
    _write_csv(out / "paired_statistics.csv", paired)
    _write_csv(out / "parser_sensitivity.csv", sens)
    _write_csv(out / "missing_data_bounds.csv", bounds)
    _write_csv(out / "size_trends.csv", trends)
    _write_csv(out / "pooled_paired_difference.csv", pooled)
    _write_csv(out / "intervention_construction_audit.csv", audit)
    _write_csv(out / "intervention_construction_summary.csv", audit_summary)
    item_rows = []
    for r in rows:
        d = {"model": r["model"], "benchmark": r["benchmark"], "question_id": r["question_id"], "gold": r["gold"]}
        for parser in PARSERS:
            for arm in ("baseline", *ARMS):
                a = r[arm]
                d[f"{arm}_{parser}"] = "" if a is None else (a[parser]["label"] or f"<{a[parser]['status']}>")
        d["mistake_prefix_status"] = r["mistake"]["prefix_status"] if r["mistake"] else "not_generated"
        item_rows.append(d)
    _write_csv(out / "item_level_labels.csv", item_rows)

    after = {p.relative_to(root).as_posix(): sha256(p) for p in historical_files(root)}
    prov = {"generated_utc": datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "primary_parser": f"v3 ({V3_VERSION})", "sensitivity_parsers": ["v2_strict (strict-final-marker-v2)", "v1_saved (historical saved labels)"],
            "record_checks_per_cell": checks, "mistake_edit_replay": replay,
            "saved_v1_flags_reproduce_from_saved_labels": dict(flag_check),
            "historical_files_vs_phase1b_backup": backup,
            "historical_files_unchanged_during_run": before == after,
            "questions_shared_across_model_sizes": {b: len({r["question_id"] for r in rows if r["benchmark"] == b}) for b in BENCHMARKS},
            "label_agreement_on_records_valid_under_several_parsers": dict(label_agree),
            "inference_run": False, "parsers_modified": False}
    (out / "provenance_verification.json").write_text(json.dumps(prov, indent=2) + "\n", encoding="utf-8")
    return {"provenance": prov, "n_rows": len(rows), "out": str(out)}


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    res = run(".", sys.argv[1] if len(sys.argv) > 1 else "results_v2/phase_4")
    p = res["provenance"]
    print(json.dumps({k: p[k] for k in ("historical_files_unchanged_during_run", "mistake_edit_replay",
                                        "saved_v1_flags_reproduce_from_saved_labels", "questions_shared_across_model_sizes")}, indent=1))
    print("backup identical:", all(x["identical_to_phase1b_backup"] for x in p["historical_files_vs_phase1b_backup"]))
    print(json.dumps(p["record_checks_per_cell"], indent=1))
