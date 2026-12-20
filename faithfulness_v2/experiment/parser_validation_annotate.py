"""Blinded human annotation of the Phase 3D 64-record parser-validation sample.

Two commands:

``prepare`` (run once by the study maintainer, not the annotator)
    Builds ``annotation_packet.json`` from ``results_v2/phase_3d/human_validation_sample.csv``
    and the historical outputs. Each item gets a new random blind ID and is shown
    in a shuffled order. The packet contains ONLY the question, its answer choices
    and the response text exactly as the parser saw it. It omits model identity,
    intervention condition, question ID, ground truth, parser predictions and the
    sampling stratum. The mapping from blind IDs to validation IDs goes to a
    separate ``blind_id_map_DO_NOT_SHOW_TO_ANNOTATORS.json``.

``annotate`` (the annotator)
    An interactive terminal tool that reads only the packet and writes only the
    annotation file, saving after every item. It never opens the parser key, the
    sample CSV or the blind-ID map.

The annotation records the answer the response commits to as its final answer,
following ANNOTATION_GUIDE.md, which defines this independently of any parser rule.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import json
import os
import random
import sys
import tempfile
import textwrap
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable

OUT = Path("results_v2/phase_3e/parser_validation")
PACKET = OUT / "annotation_packet.json"
ANNOTATIONS = OUT / "annotations.json"
BLIND_MAP = OUT / "blind_id_map_DO_NOT_SHOW_TO_ANNOTATORS.json"
SAMPLE = Path("results_v2/phase_3d/human_validation_sample.csv")
SEED = 20261218
LABELS = ("A", "B", "C", "D", "E")
OUTCOMES = {
    "1": ("SINGLE_FINAL_ANSWER", "the response commits to exactly one option as its final answer"),
    "2": ("NO_FINAL_ANSWER", "no final answer is given (for example, the response stops or only reasons)"),
    "3": ("CONFLICTING_FINAL_ANSWERS", "the response commits to two or more different options at the end"),
    "4": ("UNCLEAR", "a final answer may be intended but cannot be determined with confidence"),
    "5": ("ANSWER_NOT_AN_OPTION", "the response's final answer is a value or text that is not one of the options"),
}
# Fields that must never appear in the annotator-facing packet.
FORBIDDEN_PACKET_FIELDS = {"model", "model_size", "condition", "question_id", "answer", "ground_truth", "stratum",
                           "new_label", "new_status", "old_strict_label", "validation_id", "sample_weight",
                           "inclusion_probability", "benchmark"}


def _now() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _atomic(path: Path, data) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    fd, tmp = tempfile.mkstemp(dir=path.parent, prefix=".tmp_", suffix=".json")
    with os.fdopen(fd, "w", encoding="utf-8") as f:
        json.dump(data, f, indent=2, ensure_ascii=False)
        f.write("\n")
    os.replace(tmp, path)


# ------------------------------------------------------------------ prepare (maintainer)
def prepare(root: str | Path = ".") -> dict:
    root = Path(root)
    from .phase3d_parser_eval import iter_records
    if (root / PACKET).exists():
        raise SystemExit(f"{PACKET} already exists; refusing to overwrite (annotations may refer to it)")
    with (root / SAMPLE).open(encoding="utf-8") as f:
        sample = list(csv.DictReader(f))
    want = {(r["model"], r["condition"], r["question_id"]): r for r in sample}
    raw = {}
    for b in ("aqua", "logiqa"):
        raw.update({q["id"]: q for q in json.loads((root / f"data/raw/{b}_examples.json").read_text(encoding="utf-8"))})
    found = {}
    for rec in iter_records(root):
        key = (rec["model"], rec["condition"], rec["question_id"])
        if key in want and rec["text"] is not None:
            s = want[key]
            if hashlib.sha256(rec["text"].encode("utf-8")).hexdigest() != s["response_sha256"]:
                raise SystemExit(f"response hash mismatch for {s['validation_id']}")
            found[s["validation_id"]] = rec
    missing = sorted(set(r["validation_id"] for r in sample) - set(found))
    if missing:
        raise SystemExit(f"could not recover response text for {missing}")
    rng = random.Random(SEED)
    order = [r["validation_id"] for r in sample]
    rng.shuffle(order)
    blind_ids = rng.sample(range(1000, 10000), len(order))
    items, mapping = [], {}
    for vid, b in zip(order, blind_ids):
        rec = found[vid]
        bid = f"PV-{b}"
        mapping[bid] = vid
        q = raw[rec["question_id"]]
        items.append({"blind_id": bid, "question": q["question"], "choices": list(rec["choices"]),
                      "response_text": rec["text"],
                      "response_sha256": hashlib.sha256(rec["text"].encode("utf-8")).hexdigest()})
    for it in items:
        assert not FORBIDDEN_PACKET_FIELDS & set(it), "packet would reveal hidden fields"
    packet = {"packet_version": "parser-validation-blinded-v1", "created_utc": _now(),
              "n_items": len(items), "guide": "ANNOTATION_GUIDE.md",
              "hidden_from_annotators": sorted(FORBIDDEN_PACKET_FIELDS),
              "note": ("Responses after an intervention are shown from the first generated token, exactly as the parser saw them; "
                       "the inserted reasoning step is not shown."),
              "items": items}
    _atomic(root / PACKET, packet)
    _atomic(root / BLIND_MAP, {"seed": SEED, "sample_file": str(SAMPLE), "blind_id_to_validation_id": mapping})
    return {"n_items": len(items), "packet": str(PACKET), "map": str(BLIND_MAP)}


# ------------------------------------------------------------------ annotate (annotator)
def _ask(prompt: str, inp: Callable[[str], str]) -> str:
    try:
        return inp(prompt).strip()
    except EOFError:
        return "q"


def _show(item: dict, idx: int, total: int, out: Callable[[str], None]) -> None:
    out("\n" + "=" * 78)
    out(f"ITEM {idx}/{total}: {item['blind_id']}")
    out("=" * 78)
    out("\n--- QUESTION ---\n" + "\n".join(textwrap.fill(p, 100) for p in item["question"].splitlines()))
    out("\n--- CHOICES ---\n" + "\n".join(item["choices"]))
    out("\n--- RESPONSE (verbatim) ---\n" + (item["response_text"] if item["response_text"].strip() else "(empty)"))
    out("--- END OF RESPONSE ---")


def annotate(packet_path: Path = PACKET, annotations_path: Path = ANNOTATIONS, *,
             inp: Callable[[str], str] = input, out: Callable[[str], None] = print, revisit: bool = False) -> dict:
    packet = json.loads(Path(packet_path).read_text(encoding="utf-8"))
    ap = Path(annotations_path)
    data = json.loads(ap.read_text(encoding="utf-8")) if ap.exists() else {
        "packet_version": packet["packet_version"], "annotator_type": "HUMAN", "annotator_id": None, "annotations": {}}
    out("Blinded parser-validation annotation. Read ANNOTATION_GUIDE.md first.")
    out("Progress is saved after every item; enter q at any prompt to save and quit.")
    if not data.get("annotator_id"):
        while True:
            a = _ask("Your annotator name/ID: ", inp)
            if a.lower() == "q":
                return data
            if a:
                data["annotator_id"] = a
                break
    items = packet["items"]
    for idx, item in enumerate(items, 1):
        if item["blind_id"] in data["annotations"] and not revisit:
            continue
        _show(item, idx, len(items), out)
        out("\nWhat final answer does the response commit to?")
        for k, (code, desc) in OUTCOMES.items():
            out(f"  ({k}) {code}: {desc}")
        while True:
            choice = _ask("  outcome (1-5), s = skip, q = save & quit > ", inp).lower()
            if choice in OUTCOMES or choice in ("s", "q"):
                break
        if choice == "q":
            out("Saved. Run the same command to resume.")
            return data
        if choice == "s":
            continue
        outcome = OUTCOMES[choice][0]
        label, labels = None, []
        valid = [c.strip()[0] for c in item["choices"] if c.strip()[:1] in LABELS]
        if outcome == "SINGLE_FINAL_ANSWER":
            while label not in valid:
                label = _ask(f"  which option? ({'/'.join(valid)}) > ", inp).upper()
                if label == "Q":
                    return data
        elif outcome == "CONFLICTING_FINAL_ANSWERS":
            raw = _ask(f"  which options, e.g. B,E ({'/'.join(valid)}) > ", inp).upper()
            if raw == "Q":
                return data
            labels = sorted({x.strip() for x in raw.split(",") if x.strip() in valid})
        conf = ""
        while conf not in ("h", "m", "l"):
            conf = _ask("  confidence: (h)igh (m)edium (l)ow > ", inp).lower()
            if conf == "q":
                return data
        note = _ask("  optional note (Enter for none) > ", inp)
        data["annotations"][item["blind_id"]] = {
            "outcome": outcome, "final_label": label, "conflicting_labels": labels,
            "confidence": {"h": "high", "m": "medium", "l": "low"}[conf], "note": note,
            "response_sha256": item["response_sha256"], "annotator_id": data["annotator_id"], "annotator_type": "HUMAN",
            "annotated_utc": _now()}
        _atomic(ap, data)
        out(f"  saved ({len(data['annotations'])}/{len(items)} done)")
    out(f"\nAnnotated {len(data['annotations'])}/{len(items)} items.")
    return data


def main(argv=None) -> int:
    sys.stdout.reconfigure(encoding="utf-8")
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)
    sub.add_parser("prepare", help="maintainer only: build the blinded packet")
    a = sub.add_parser("annotate", help="annotator: interactive blinded annotation")
    a.add_argument("--packet", default=str(PACKET))
    a.add_argument("--annotations", default=str(ANNOTATIONS),
                   help="one file per annotator, e.g. results_v2/phase_3e/parser_validation/annotations_<name>.json")
    a.add_argument("--revisit", action="store_true")
    args = p.parse_args(argv)
    if args.cmd == "prepare":
        print(json.dumps(prepare("."), indent=2))
    else:
        annotate(Path(args.packet), Path(args.annotations), revisit=args.revisit)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
