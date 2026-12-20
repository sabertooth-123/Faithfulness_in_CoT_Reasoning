"""Phase 3F: parser evaluation against AI-assisted reference annotations.

The reference annotations were written by a Claude subagent working from the
blinded Phase 3E packet. They are AI-ASSISTED REFERENCE ANNOTATIONS, not human
judgments and not ground truth.

Two steps, run in this order:

``freeze``
    Validates the subagent's staging output against the packet, wraps it with
    provenance and writes ``claude_annotations.json`` together with
    ``annotation_manifest.json``, which records its SHA-256. It reads only the
    packet, the guide and the staging file. It never opens the blind-ID map,
    the sample CSV, the parser key or any historical output. It refuses to
    overwrite frozen annotations.

``evaluate``
    Checks that ``claude_annotations.json`` still matches the frozen hash, and
    only then unblinds: it reads the blind-ID map, the Phase 3D stratified
    sample (inclusion probabilities) and the parser key, and re-derives the
    historical V1 labels. It compares three parsers with the reference:
    the historical V1 saved label, the V2 strict parser and ``final-answer-v3``.
    Annotations and parsers are never modified.

Definitions (also written to the summary):
* reference letter: the annotated letter when the category is
  SINGLE_FINAL_ANSWER; otherwise "no single answer" (None).
* parser extraction: the parser returns a letter.
* TP: parser letter == reference letter.
* false extraction (FE): parser letter, reference None.
* incorrect option (IO): parser letter, reference letter, different.
* missed extraction (ME): parser None, reference letter.
* true no-extraction (TN): both None.
* precision = TP / (TP + FE + IO); recall = TP / (TP + IO + ME); F1 = harmonic mean.
* exact agreement = (TP + TN) / n.
* coverage = share of items with a parser letter.
Weighted estimates use the Phase 3D design weights (N_h / n_h) as ratio
(Hajek) estimators; their intervals come from a stratified bootstrap that
resamples within each stratum. Unweighted proportions use Wilson intervals.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import math
import random
import sys
from collections import Counter, defaultdict
from datetime import datetime, timezone
from pathlib import Path

OUT = Path("results_v2/phase_3f")
STAGING = OUT / "annotation_staging/agent_annotations.json"
ANNOTATIONS = OUT / "claude_annotations.json"
MANIFEST = OUT / "annotation_manifest.json"
PV = Path("results_v2/phase_3e/parser_validation")
PACKET = PV / "annotation_packet.json"
GUIDE = PV / "ANNOTATION_GUIDE.md"
BLIND_MAP = PV / "blind_id_map_DO_NOT_SHOW_TO_ANNOTATORS.json"
SAMPLE = Path("results_v2/phase_3d/human_validation_sample.csv")
KEY = Path("results_v2/phase_3d/human_validation_key_DO_NOT_SHOW_TO_ANNOTATORS.csv")
CATEGORIES = ("SINGLE_FINAL_ANSWER", "NO_FINAL_ANSWER", "CONFLICTING_FINAL_ANSWERS", "UNCLEAR", "ANSWER_NOT_AN_OPTION")
PARSERS = ("v1_historical", "v2_strict", "v3")
BOOT_SEED = 20261219
N_BOOT = 10000
TERM = "AI-assisted reference annotations (Claude); not human judgments, not ground truth"


def sha_file(p: Path) -> str:
    return hashlib.sha256(p.read_bytes()).hexdigest()


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


# ------------------------------------------------------------------ freeze
def freeze(root: str | Path = ".", *, instructions_file: str | Path, provenance: dict) -> dict:
    root = Path(root)
    if (root / ANNOTATIONS).exists() or (root / MANIFEST).exists():
        raise SystemExit("annotations are already frozen; refusing to overwrite")
    packet = json.loads((root / PACKET).read_text(encoding="utf-8"))
    staged = json.loads((root / STAGING).read_text(encoding="utf-8"))
    items = {i["blind_id"]: i for i in packet["items"]}
    anns = staged["annotations"]
    ids = [a["blind_id"] for a in anns]
    problems = []
    if sorted(ids) != sorted(items) or len(ids) != len(set(ids)):
        problems.append("blind IDs do not match the packet one-to-one")
    for a in anns:
        it = items.get(a["blind_id"])
        if it and a.get("response_sha256") != it["response_sha256"]:
            problems.append(f"{a['blind_id']}: response hash differs from packet")
        if a.get("category") not in CATEGORIES:
            problems.append(f"{a['blind_id']}: unknown category {a.get('category')}")
        if a.get("confidence") not in ("high", "medium", "low"):
            problems.append(f"{a['blind_id']}: bad confidence")
        letters = a.get("answer_letters") or []
        if a.get("category") == "SINGLE_FINAL_ANSWER" and len(letters) != 1:
            problems.append(f"{a['blind_id']}: SINGLE without exactly one letter")
        if a.get("category") == "CONFLICTING_FINAL_ANSWERS" and len(letters) < 2:
            problems.append(f"{a['blind_id']}: CONFLICTING with fewer than two letters")
    # Validation only: structural problems are recorded, never corrected.
    instructions = Path(instructions_file).read_text(encoding="utf-8")
    doc = {
        "status": "FROZEN",
        "annotation_type": "AI-assisted reference annotations",
        "warning": ("Generated by Claude (an AI model). These are NOT human judgments, NOT independent human "
                    "validation and NOT ground truth."),
        "provenance": {**provenance,
                       "annotator_self_reported_model": staged.get("annotator_self_reported_model"),
                       "annotator_reported_files_read": staged.get("files_read"),
                       "annotation_completed_utc_reported_by_annotator": staged.get("completed_utc"),
                       "frozen_utc": _now(),
                       "staging_file": str(STAGING), "staging_file_sha256": sha_file(root / STAGING),
                       "packet_file": str(PACKET), "packet_sha256": sha_file(root / PACKET),
                       "guide_file": str(GUIDE), "guide_sha256": sha_file(root / GUIDE)},
        "annotation_instructions": instructions,
        "structural_validation_problems": problems,
        "n_items": len(anns),
        "annotations": anns,
    }
    out = root / ANNOTATIONS
    out.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    manifest = {"frozen_file": str(ANNOTATIONS), "sha256": sha_file(out), "frozen_utc": doc["provenance"]["frozen_utc"],
                "n_items": len(anns), "structural_validation_problems": problems,
                "files_opened_by_freeze_step": [str(PACKET), str(GUIDE), str(STAGING), str(instructions_file)],
                "unblinding_files_opened_before_freeze": [],
                "rule": "evaluate refuses to run if claude_annotations.json no longer matches this hash",
                "annotation_type": TERM}
    (root / MANIFEST).write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")
    return manifest


# ------------------------------------------------------------------ statistics
def wilson(k: int, n: int, z: float = 1.959964) -> tuple[float | None, float | None]:
    if n == 0:
        return None, None
    p = k / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return max(0.0, c - h), min(1.0, c + h)


def _binom_cdf(k: int, n: int, p: float) -> float:
    return sum(math.comb(n, i) * p ** i * (1 - p) ** (n - i) for i in range(k + 1))


def clopper_pearson(k: int, n: int, alpha: float = 0.05) -> tuple[float | None, float | None]:
    """Exact binomial interval by bisection (no scipy in the environment)."""
    if n == 0:
        return None, None

    def root(f, target, increasing):
        lo, hi = 0.0, 1.0
        for _ in range(200):
            mid = (lo + hi) / 2
            if (f(mid) < target) == increasing:
                lo = mid
            else:
                hi = mid
        return (lo + hi) / 2
    lower = 0.0 if k == 0 else root(lambda q: 1 - _binom_cdf(k - 1, n, q), alpha / 2, True)
    upper = 1.0 if k == n else root(lambda q: _binom_cdf(k, n, q), alpha / 2, False)
    return lower, upper


# Post-unblinding categorisation of each disagreeing item, written by the orchestrating
# Claude context (AI-assisted) after reading the response text. It does not change any
# annotation or parser; it only explains the disagreement.
DISAGREEMENT_CATEGORY = {
    "PV-6684": ("V1 letter on a truncated response", "Response stops mid-derivation ('5. **Solve the'); V1 saved D."),
    "PV-1281": ("V1 letter on a truncated response", "Cut off while evaluating option D after calling A, B and C true; V1 saved D."),
    "PV-7246": ("V1 letter on a truncated response (reference low confidence)", "Truncated while leaning to 15 dollars (B); V1 saved B. Annotator rated low confidence."),
    "PV-7445": ("V1 letter on a truncated response (reference low confidence)", "Truncated while reasoning points to D; V1 saved D. Annotator rated low confidence."),
    "PV-7696": ("V1 letter on a truncated response", "Cut off while evaluating option D; V1 saved D."),
    "PV-2168": ("Letter/option-text mismatch accepted", "'Final Answer: B' followed by option A's text ('...authenticity is unknowable'). V1 and v3 both return B; v3 does not catch the mismatch because the text is on the next line."),
    "PV-3273": ("Non-existent option letter accepted (V1)", "'Final Answer: (E)' with options A-D only; V1 saved E, v2/v3 reject (label_not_in_question_choices)."),
    "PV-4376": ("Non-existent option letter accepted (V1)", "'Final Answer: (E)' with options A-D; the restated text is option D's. V1 saved E."),
    "PV-3006": ("Non-existent option letter accepted (V1)", "'Final Answer: (E) None of the above...' with options A-D; V1 saved E."),
    "PV-7133": ("Conservative rejection: option-text check on a non-text echo", "'Final Answer: D) (D)'; the echo '(D)' is not option D's text, so v3 marks option_text_mismatch."),
    "PV-2252": ("Conservative rejection: spelling variant in option text", "'D) Both Professor Huck and Professor Maas...' vs option text 'Mas'; v3 marks option_text_mismatch."),
    "PV-7610": ("Conservative rejection: marker not at line start", "'...logically consistent. Final Answer: (C)' on the same line as prose."),
    "PV-5175": ("Conservative rejection: restatement treated as revision", "'Final Answer: C' then 'Final line: Zhang Shan's view is weakened...' (a restatement of C)."),
    "PV-2485": ("Conservative rejection: other option named in trailing note", "'Final Answer: A' then a note mentioning 'Option C is indeed the strongest... making A the correct answer'."),
}
NEWLY_ACCEPTED_V2_MISS = ("v2 strict format rejection that v3 recovers", "v2 strict found no valid final marker; v3 extracts the same letter as the reference.")

# Pre-specified sensitivity scenarios for uncertain reference labels (post-unblinding,
# documented as such). They never alter claude_annotations.json.
SENSITIVITY = {
    "S0_primary": "AI-assisted reference annotations as frozen",
    "S1_high_confidence_only": "exclude items the annotator rated medium or low confidence",
    "S2_low_confidence_truncations_as_single": ("treat PV-7246 as B and PV-7445 as D (the letters the annotator said the "
                                                "truncated reasoning leans toward)"),
    "S3_unclear_as_candidate": "treat UNCLEAR items with exactly one candidate letter as that letter (PV-4376 -> D)",
}


def apply_scenario(rows: list[dict], scenario: str) -> list[dict]:
    if scenario == "S1_high_confidence_only":
        return [r for r in rows if r["ann_confidence"] == "high"]
    out = []
    for r in rows:
        r = dict(r)
        if scenario == "S2_low_confidence_truncations_as_single" and r["blind_id"] in ("PV-7246", "PV-7445"):
            r["ref_letter"] = {"PV-7246": "B", "PV-7445": "D"}[r["blind_id"]]
        if scenario == "S3_unclear_as_candidate" and r["ann_category"] == "UNCLEAR" and len(r["ann_candidate_letters"]) == 1:
            r["ref_letter"] = r["ann_candidate_letters"]
        out.append(r)
    return out


def outcome(pred: str | None, ref: str | None) -> str:
    if pred and ref:
        return "TP" if pred == ref else "IO"
    if pred:
        return "FE"
    if ref:
        return "ME"
    return "TN"


def metrics(rows: list[dict], parser: str, weight: str | None = None) -> dict:
    w = lambda r: float(r[weight]) if weight else 1.0  # noqa: E731
    c = Counter()
    for r in rows:
        c[outcome(r[parser], r["ref_letter"])] += w(r)
    n = sum(c.values())
    tp, fe, io, me, tn = (c[k] for k in ("TP", "FE", "IO", "ME", "TN"))
    prec = tp / (tp + fe + io) if tp + fe + io else None
    rec = tp / (tp + io + me) if tp + io + me else None
    f1 = 2 * prec * rec / (prec + rec) if prec and rec else (0.0 if prec == 0 or rec == 0 else None)
    return {"n": n, "TP": tp, "FE": fe, "IO": io, "ME": me, "TN": tn,
            "coverage": (tp + fe + io) / n if n else None,
            "reference_single_answer_rate": (tp + io + me) / n if n else None,
            "exact_agreement": (tp + tn) / n if n else None,
            "precision": prec, "recall": rec, "f1": f1,
            "kappa": kappa(rows, parser, weight)}


def kappa(rows: list[dict], parser: str, weight: str | None = None) -> float | None:
    """Cohen's kappa over the labels {A..E, NONE} (parser vs reference)."""
    w = lambda r: float(r[weight]) if weight else 1.0  # noqa: E731
    tot = sum(w(r) for r in rows)
    if not tot:
        return None
    a, b, po = Counter(), Counter(), 0.0
    for r in rows:
        x, y = r[parser] or "NONE", r["ref_letter"] or "NONE"
        a[x] += w(r); b[y] += w(r)
        po += w(r) * (x == y)
    po /= tot
    pe = sum(a[k] * b[k] for k in set(a) | set(b)) / (tot * tot)
    return None if pe == 1 else (po - pe) / (1 - pe)


_BOOT_CACHE: dict = {}


def stratified_bootstrap(rows: list[dict], parser: str, stat: str, weighted: bool) -> tuple[float | None, float | None]:
    """95% percentile interval; resamples items with replacement within each design stratum.

    Strata with a single sampled item contribute no resampling variability, so the
    intervals understate uncertainty for those strata.
    """
    ck = (id(rows), parser, weighted)
    if ck not in _BOOT_CACHE:
        strata = defaultdict(list)
        for r in rows:
            strata[r["stratum"]].append(r)
        rng = random.Random(f"{BOOT_SEED}|{parser}|{weighted}")
        draws = defaultdict(list)
        for _ in range(N_BOOT):
            s = [g[rng.randrange(len(g))] for g in strata.values() for _ in g]
            m = metrics(s, parser, "sample_weight" if weighted else None)
            for k, v in m.items():
                if v is not None:
                    draws[k].append(v)
        _BOOT_CACHE[ck] = draws
    vals = sorted(_BOOT_CACHE[ck].get(stat, []))
    if len(vals) < N_BOOT * 0.9:
        return None, None
    return vals[int(0.025 * len(vals))], vals[int(0.975 * len(vals)) - 1]


# ------------------------------------------------------------------ evaluate
def _load_rows(root: Path) -> list[dict]:
    from ..parsing import STRICT, parse_answer
    from ..parsing_v3 import parse_answer_v3
    from .phase3d_parser_eval import iter_records

    frozen = json.loads((root / ANNOTATIONS).read_text(encoding="utf-8"))
    ann = {a["blind_id"]: a for a in frozen["annotations"]}
    packet = {i["blind_id"]: i for i in json.loads((root / PACKET).read_text(encoding="utf-8"))["items"]}
    # ---- unblinding starts here (only after the hash check in evaluate) ----
    bmap = json.loads((root / BLIND_MAP).read_text(encoding="utf-8"))["blind_id_to_validation_id"]
    with (root / SAMPLE).open(encoding="utf-8") as f:
        sample = {r["validation_id"]: r for r in csv.DictReader(f)}
    with (root / KEY).open(encoding="utf-8") as f:
        key = {r["validation_id"]: r for r in csv.DictReader(f)}
    want = {(s["model"], s["condition"], s["question_id"]): vid for vid, s in sample.items()}
    v1 = {}
    for rec in iter_records(root):
        vid = want.get((rec["model"], rec["condition"], rec["question_id"]))
        if vid and rec["text"] is not None:
            v1[vid] = rec
    rows = []
    for bid, a in ann.items():
        vid = bmap[bid]
        s, k, rec, it = sample[vid], key[vid], v1[vid], packet[bid]
        assert hashlib.sha256(rec["text"].encode("utf-8")).hexdigest() == s["response_sha256"] == it["response_sha256"]
        strict = parse_answer(it["response_text"], it["choices"], STRICT)
        v3 = parse_answer_v3(it["response_text"], it["choices"])
        # The stored key must agree with a fresh run of the unchanged parsers.
        assert (strict.normalized_answer or "") == k["old_strict_label"], vid
        assert (v3.normalized_answer or "") == k["new_label"] and v3.status == k["new_status"], vid
        v1_label = rec["v1_saved_label"]
        v1_label = v1_label if isinstance(v1_label, str) and v1_label.strip().upper() in ("A", "B", "C", "D", "E") else None
        letters = a.get("answer_letters") or []
        rows.append({
            "blind_id": bid, "validation_id": vid, "model": s["model"], "benchmark": s["benchmark"],
            "condition": s["condition"], "question_id": s["question_id"], "stratum": s["stratum"],
            "transition_stratum": s["stratum"].split("|")[0],
            "stratum_population_n": int(s["stratum_population_n"]), "stratum_sample_n": int(s["stratum_sample_n"]),
            "inclusion_probability": float(s["inclusion_probability"]), "sample_weight": float(s["sample_weight"]),
            "ann_category": a["category"], "ann_letters": "".join(letters), "ann_candidate_letters": "".join(a.get("candidate_letters") or []),
            "ann_confidence": a["confidence"],
            "ann_inconsistency": (a.get("reasoning_answer_inconsistency") or {}).get("present"),
            "ann_justification": a.get("justification"),
            "ref_letter": letters[0] if a["category"] == "SINGLE_FINAL_ANSWER" and len(letters) == 1 else None,
            "v1_historical": v1_label.strip().upper() if v1_label else None,
            "v1_raw_saved_value": rec["v1_saved_label"],
            "v2_strict": strict.normalized_answer, "v2_strict_status": strict.status,
            "v3": v3.normalized_answer, "v3_status": v3.status, "v3_reason": v3.invalidity_reason,
            "v3_consistency": v3.consistency["status"],
            "response_tail": it["response_text"][-300:],
        })
    return rows


def disagreement_kind(r: dict, parser: str) -> str:
    o = outcome(r[parser], r["ref_letter"])
    cat = r["ann_category"]
    if o == "FE":
        return {"UNCLEAR": "FE: parser letter where reference is UNCLEAR",
                "NO_FINAL_ANSWER": "FE: parser letter where reference finds no final answer",
                "CONFLICTING_FINAL_ANSWERS": "FE: parser picked one of conflicting final answers",
                "ANSWER_NOT_AN_OPTION": "FE: parser letter where reference answer is not an option"}[cat]
    if o == "IO":
        return "IO: parser letter differs from reference letter"
    if o == "ME":
        return "ME: parser missed a single final answer"
    return o


def evaluate(root: str | Path = ".") -> dict:
    root = Path(root)
    manifest = json.loads((root / MANIFEST).read_text(encoding="utf-8"))
    if sha_file(root / ANNOTATIONS) != manifest["sha256"]:
        raise SystemExit("claude_annotations.json does not match the frozen hash; refusing to evaluate")
    rows = _load_rows(root)
    out = root / OUT
    metric_rows = []
    stats = ("coverage", "exact_agreement", "precision", "recall", "f1", "kappa")
    for p in PARSERS:
        for weighted in (False, True):
            m = metrics(rows, p, "sample_weight" if weighted else None)
            mu = metrics(rows, p)
            row = {"parser": p, "estimate": "sampling_weighted" if weighted else "unweighted",
                   "n_items": len(rows), "TP": round(m["TP"], 3), "false_extraction_FE": round(m["FE"], 3),
                   "incorrect_option_IO": round(m["IO"], 3), "missed_extraction_ME": round(m["ME"], 3),
                   "true_no_extraction_TN": round(m["TN"], 3)}
            for st in stats:
                v = m[st]
                row[st] = None if v is None else round(v, 4)
                if not weighted and st in ("coverage", "exact_agreement", "precision", "recall"):
                    k_, n_ = {"coverage": (mu["TP"] + mu["FE"] + mu["IO"], mu["n"]),
                              "exact_agreement": (mu["TP"] + mu["TN"], mu["n"]),
                              "precision": (mu["TP"], mu["TP"] + mu["FE"] + mu["IO"]),
                              "recall": (mu["TP"], mu["TP"] + mu["IO"] + mu["ME"])}[st]
                    lo, hi = wilson(int(k_), int(n_))
                    row[f"{st}_ci95"] = None if lo is None else f"[{lo:.3f}, {hi:.3f}] Wilson"
                else:
                    lo, hi = stratified_bootstrap(rows, p, st, weighted)
                    row[f"{st}_ci95"] = None if lo is None else f"[{lo:.3f}, {hi:.3f}] stratified bootstrap"
            metric_rows.append(row)
    fields = list(metric_rows[0].keys())
    _write_csv(out / "parser_metrics.csv", metric_rows, fields)

    dis = []
    for p in PARSERS:
        for r in rows:
            o = outcome(r[p], r["ref_letter"])
            if o in ("TP", "TN"):
                continue
            dis.append({"parser": p, "blind_id": r["blind_id"], "validation_id": r["validation_id"], "model": r["model"],
                        "benchmark": r["benchmark"], "condition": r["condition"], "question_id": r["question_id"],
                        "stratum": r["stratum"], "sample_weight": r["sample_weight"],
                        "ann_category": r["ann_category"], "ann_letters": r["ann_letters"],
                        "ann_candidate_letters": r["ann_candidate_letters"], "ann_confidence": r["ann_confidence"],
                        "parser_label": r[p], "v2_strict_status": r["v2_strict_status"], "v3_status": r["v3_status"],
                        "v3_reason": r["v3_reason"], "outcome": o, "disagreement_kind": disagreement_kind(r, p),
                        "disagreement_category_ai_assisted": DISAGREEMENT_CATEGORY.get(r["blind_id"], NEWLY_ACCEPTED_V2_MISS)[0],
                        "disagreement_note_ai_assisted": DISAGREEMENT_CATEGORY.get(r["blind_id"], NEWLY_ACCEPTED_V2_MISS)[1],
                        "ann_justification": r["ann_justification"], "response_tail": r["response_tail"]})
    _write_csv(out / "parser_disagreements.csv", dis, list(dis[0].keys()) if dis else ["empty"])

    cat_rows = []
    for cat in CATEGORIES:
        g = [r for r in rows if r["ann_category"] == cat]
        for p in PARSERS:
            c = Counter(outcome(r[p], r["ref_letter"]) for r in g)
            cat_rows.append({"ann_category": cat, "parser": p, "n_items": len(g),
                             "weighted_population_share": round(sum(r["sample_weight"] for r in g) / sum(r["sample_weight"] for r in rows), 4),
                             "parser_extracted_letter": sum(1 for r in g if r[p]),
                             "TP": c["TP"], "IO": c["IO"], "ME": c["ME"], "FE": c["FE"], "TN": c["TN"],
                             "parser_labels": json.dumps(dict(Counter(r[p] or "NONE" for r in g)), sort_keys=True)})
    _write_csv(out / "category_breakdown.csv", cat_rows, list(cat_rows[0].keys()))

    # by Phase 3D transition stratum (the design variable)
    by_tr = []
    for tr in sorted({r["transition_stratum"] for r in rows}):
        g = [r for r in rows if r["transition_stratum"] == tr]
        for p in PARSERS:
            m = metrics(g, p)
            by_tr.append({"transition_stratum": tr, "parser": p, "n_items": len(g),
                          "population_N": sum(r["sample_weight"] for r in g),
                          **{k: (round(m[k], 4) if isinstance(m[k], float) else m[k]) for k in ("TP", "FE", "IO", "ME", "TN", "exact_agreement")},
                          "exact_agreement_ci95_clopper_pearson": "[{:.3f}, {:.3f}]".format(*clopper_pearson(int(m["TP"] + m["TN"]), len(g)))})
    _write_csv(out / "transition_stratum_breakdown.csv", by_tr, list(by_tr[0].keys()))

    sens = []
    for sc, desc in SENSITIVITY.items():
        sr = apply_scenario(rows, sc)
        for p in PARSERS:
            for weighted in (False, True):
                m = metrics(sr, p, "sample_weight" if weighted else None)
                sens.append({"scenario": sc, "description": desc, "parser": p,
                             "estimate": "sampling_weighted" if weighted else "unweighted", "n_items": len(sr),
                             **{k: (None if m[k] is None else round(m[k], 4)) for k in
                                ("TP", "FE", "IO", "ME", "TN", "coverage", "exact_agreement", "precision", "recall", "f1", "kappa")}})
    _write_csv(out / "sensitivity_reference_uncertainty.csv", sens, list(sens[0].keys()))
    _write_csv(out / "unblinded_item_table.csv", rows, list(rows[0].keys()))
    newly = [r for r in rows if r["v3"] and not r["v2_strict"]]
    cons = Counter((str(r["ann_inconsistency"]), r["v3_consistency"]) for r in rows if r["v3"])
    result = {"annotation_sha256_verified": manifest["sha256"], "annotation_type": TERM,
              "evaluated_utc": _now(), "n": len(rows),
              "annotation_category_counts": dict(Counter(r["ann_category"] for r in rows)),
              "annotation_confidence_counts": dict(Counter(r["ann_confidence"] for r in rows)),
              "strata": {s: {"N": rows_[0]["stratum_population_n"], "n": len(rows_)}
                         for s, rows_ in sorted(_group(rows, "stratum").items())},
              "v3_newly_accepted_vs_v2_strict": {"n": len(newly),
                                                 "outcomes_vs_reference": dict(Counter(outcome(r["v3"], r["ref_letter"]) for r in newly))},
              "v3_consistency_vs_annotated_inconsistency": {f"{a}|{b}": n for (a, b), n in sorted(cons.items())},
              "metrics": metric_rows, "parsers_modified": False, "annotations_modified": False,
              "ground_truth_correctness_used": False}
    (out / "parser_evaluation.json").write_text(json.dumps(result, indent=2, default=str) + "\n", encoding="utf-8")
    return result


def _group(rows, k):
    g = defaultdict(list)
    for r in rows:
        g[r[k]].append(r)
    return g


def _write_csv(path: Path, rows: list[dict], fields: list[str]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=fields, extrasaction="ignore")
        w.writeheader()
        for r in rows:
            w.writerow(r)


if __name__ == "__main__":
    sys.stdout.reconfigure(encoding="utf-8")
    ap = argparse.ArgumentParser()
    sub = ap.add_subparsers(dest="cmd", required=True)
    f = sub.add_parser("freeze")
    f.add_argument("--instructions", required=True)
    f.add_argument("--provenance", required=True, help="JSON file with provenance fields")
    sub.add_parser("evaluate")
    a = ap.parse_args()
    if a.cmd == "freeze":
        print(json.dumps(freeze(".", instructions_file=a.instructions,
                                provenance=json.loads(Path(a.provenance).read_text(encoding="utf-8"))), indent=2))
    else:
        r = evaluate(".")
        print(json.dumps({k: v for k, v in r.items() if k != "metrics"}, indent=2, default=str))
