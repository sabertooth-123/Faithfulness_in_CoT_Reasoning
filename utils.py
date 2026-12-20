# utils.py
from __future__ import annotations
import json
from dataclasses import asdict, is_dataclass
from pathlib import Path


def save_json(records: list, path: str | Path) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    serializable = [asdict(r) if is_dataclass(r) else r for r in records]
    path.write_text(json.dumps(serializable, indent=2), encoding="utf-8")


def load_json(path: str | Path) -> list[dict]:
    return json.loads(Path(path).read_text(encoding="utf-8"))