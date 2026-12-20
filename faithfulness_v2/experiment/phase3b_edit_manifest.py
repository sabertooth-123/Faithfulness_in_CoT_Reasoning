"""Build the versioned, span-bound ``candidate_edits.json`` from the AI-assisted source.

Binding uses the automatic inventory (no edits applied), so every entry records
the exact span it was written against. An existing manifest file is never
overwritten: a new versioned file name is required.
"""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
from typing import Any

from .phase3b_candidate_edits_source import AUTHOR, EDITS
from .phase3b_final import CANDIDATE_PROTOCOL_VERSION, build_inventory

EDIT_MANIFEST_VERSION = "phase3b-final-candidate-edits-v1"


def build_edit_manifest(root: str | Path) -> dict[str, Any]:
    inv = build_inventory(root)
    by_id = {r["question_id"]: r for r in inv["records"]}
    entries = []
    for qid, fields in EDITS.items():
        r = by_id[qid]
        if "start_char" not in r:
            raise ValueError(f"{qid}: no target step to bind")
        entry = {"question_id": qid, "start_char": r["start_char"], "end_char": r["end_char"],
                 "original_target": r["original_target"], "source_span_sha256": r["source_span_sha256"],
                 "order_key": r["order_key"], **AUTHOR, **fields}
        for key in ("mistake", "paraphrase"):
            if key in entry:
                entry[key] = {**entry[key], "construction": "ai_assisted", "author_type": "AI_ASSISTED"}
        entries.append(entry)
    entries.sort(key=lambda e: e["order_key"])
    body = {"manifest_version": EDIT_MANIFEST_VERSION, "candidate_protocol_version": CANDIDATE_PROTOCOL_VERSION,
            "provenance": "AI_ASSISTED recommendations; not human-reviewed; no generation outcomes consulted",
            "baseline_sha256": inv["baseline_sha256"], "questions_sha256": inv["questions_sha256"],
            "edits": entries}
    body["content_sha256"] = hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    return body


def write_edit_manifest(root: str | Path, out: str | Path, *, supersede_reason: str | None = None) -> Path:
    """Write the manifest. A different existing manifest is never silently
    replaced: without ``supersede_reason`` this raises; with it, the old file is
    archived byte-for-byte under ``candidate_edits_history/`` and the new file
    records the revision number, the superseded hash and the reason."""
    out = Path(out)
    body = build_edit_manifest(root)
    if out.exists():
        old_bytes = out.read_bytes()
        old = json.loads(old_bytes.decode("utf-8"))
        if old.get("edits") == body["edits"] and old.get("baseline_sha256") == body["baseline_sha256"]:
            return out
        if not supersede_reason or not supersede_reason.strip():
            raise FileExistsError(f"{out} exists with different content; pass an explicit supersede reason")
        history = out.parent / "candidate_edits_history"
        history.mkdir(parents=True, exist_ok=True)
        rev = int(old.get("revision", 1))
        archive = history / f"candidate_edits.rev{rev:03d}.{old.get('content_sha256', 'nohash')[:12]}.json"
        if archive.exists():
            raise FileExistsError(f"{archive} already exists")
        archive.write_bytes(old_bytes)
        prior = list(old.get("revision_history", []))
        prior.append({"revision": rev, "content_sha256": old.get("content_sha256"),
                      "archived_as": archive.name, "superseded_because": supersede_reason})
        body = {k: v for k, v in body.items() if k != "content_sha256"}
        body["revision"] = rev + 1
        body["revision_history"] = prior
        body["content_sha256"] = hashlib.sha256(json.dumps(body, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(json.dumps(body, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return out
