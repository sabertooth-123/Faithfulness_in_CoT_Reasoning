"""Atomic, immutable-config checkpoints with integrity verification and a run lock.

Phase 3B corrections
--------------------
* Record-level checksum: every saved arm record carries ``record_sha256`` over
  its canonical JSON; any edit to the stored file (including token IDs whose
  separate metadata hashes were left untouched) is detected on load.
* Content re-hashing (schema ``phase3b-checkpoint-v2``): stored
  ``input_token_ids``, ``generated_token_ids``, ``raw_continuation`` and the
  actual generation settings are re-hashed on load and compared with their
  recorded hashes; an optional decoder re-decodes generated IDs.
* No destructive overwrite: ``overwrite=True`` is refused. A completed arm can
  never be replaced; a failed arm is archived under ``attempts/`` before a
  retry is written, preserving retry provenance.
* Run lock: one writer per run directory (``.run.lock`` created with
  O_EXCL). An abandoned lock is never removed silently: recovery requires the
  exact lock id, refuses if the owning process is still alive on this host,
  and archives the lock file under ``locks_history/``.
"""
from __future__ import annotations

import hashlib
import json
import os
import platform
import shutil
import tempfile
import uuid
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

RECORD_SCHEMA_VERSION = "phase3b-checkpoint-v2"
LOCK_NAME = ".run.lock"


def digest(value) -> str:
    payload = value if isinstance(value, bytes) else json.dumps(value, sort_keys=True, ensure_ascii=False, separators=(",", ":")).encode()
    return hashlib.sha256(payload).hexdigest()


def token_ids_sha256(ids) -> str:
    """Same formula as prompt_builder/generation: compact JSON list."""
    return hashlib.sha256(json.dumps(list(ids), separators=(",", ":")).encode()).hexdigest()


def text_sha256(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def settings_sha256(settings: dict) -> str:
    return hashlib.sha256(json.dumps(settings, sort_keys=True, separators=(",", ":"), default=str).encode()).hexdigest()


def record_sha256(record: dict) -> str:
    return digest({k: v for k, v in record.items() if k != "record_sha256"})


def atomic_json(path: str | Path, value, fsync: bool = True) -> None:
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    data = json.dumps(value, ensure_ascii=False, sort_keys=True, indent=2).encode("utf-8")
    fd, tmp = tempfile.mkstemp(prefix=f".{path.name}.", suffix=".tmp", dir=path.parent)
    try:
        with os.fdopen(fd, "wb") as f:
            f.write(data); f.flush()
            if fsync: os.fsync(f.fileno())
        os.replace(tmp, path)
    finally:
        if os.path.exists(tmp): os.unlink(tmp)


# ------------------------------------------------------------------ run lock
def _pid_alive(pid: int) -> bool | None:
    """True/False if determinable; None if unknown. Never sends a signal on Windows."""
    if not isinstance(pid, int) or pid <= 0:
        return None
    if os.name == "nt":
        import ctypes
        from ctypes import wintypes
        kernel32 = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel32.OpenProcess.restype = wintypes.HANDLE
        handle = kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return ctypes.get_last_error() == 5  # access denied => exists
        try:
            code = wintypes.DWORD()
            if not kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                return None
            return code.value == 259  # STILL_ACTIVE
        finally:
            kernel32.CloseHandle(handle)
    try:
        os.kill(pid, 0)
        return True
    except ProcessLookupError:
        return False
    except PermissionError:
        return True


class RunLockError(RuntimeError):
    pass


class RunLock:
    def __init__(self, root: Path, experiment_id: str):
        self.root, self.experiment_id = Path(root), experiment_id
        self.path = self.root / LOCK_NAME
        self.lock_id: str | None = None

    def acquire(self) -> str:
        info = {"lock_id": uuid.uuid4().hex, "pid": os.getpid(), "host": platform.node(),
                "experiment_id": self.experiment_id, "created_utc": datetime.now(timezone.utc).isoformat()}
        try:
            fd = os.open(self.path, os.O_CREAT | os.O_EXCL | os.O_WRONLY)
        except FileExistsError:
            try:
                held = json.loads(self.path.read_text(encoding="utf-8"))
            except Exception:
                held = {"unreadable": True}
            raise RunLockError(f"run directory is locked by another writer: {held}. If that process is gone, "
                               f"recover explicitly with recover_abandoned_lock(root, lock_id).")
        with os.fdopen(fd, "w", encoding="utf-8") as f:
            json.dump(info, f)
        self.lock_id = info["lock_id"]
        return self.lock_id

    def release(self) -> None:
        if not self.lock_id:
            return
        try:
            held = json.loads(self.path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            self.lock_id = None; return
        if held.get("lock_id") != self.lock_id:
            raise RunLockError("lock file no longer belongs to this writer; refusing to remove it")
        os.unlink(self.path)
        self.lock_id = None


def recover_abandoned_lock(run_root: str | Path, lock_id: str, *, reason: str) -> Path:
    """Explicitly archive an abandoned lock. Requires the exact lock id."""
    run_root = Path(run_root); path = run_root / LOCK_NAME
    if not reason or not reason.strip():
        raise ValueError("a recovery reason is required")
    held = json.loads(path.read_text(encoding="utf-8"))
    if held.get("lock_id") != lock_id:
        raise RunLockError("lock id does not match the current lock; refusing recovery")
    if held.get("host") == platform.node() and _pid_alive(held.get("pid")) is True:
        raise RunLockError(f"lock owner pid {held.get('pid')} is still alive on this host; refusing recovery")
    archive = run_root / "locks_history" / f"{lock_id}.abandoned.json"
    archive.parent.mkdir(parents=True, exist_ok=True)
    atomic_json(archive, {**held, "recovered_utc": datetime.now(timezone.utc).isoformat(),
                          "recovered_by_pid": os.getpid(), "recovery_reason": reason})
    os.unlink(path)
    return archive


# ------------------------------------------------------------ checkpoint store
_COMPLETE_REQUIRED = ("raw_continuation", "generated_token_ids", "input_token_ids", "intervention_hash",
                      "rendered_input_sha256", "input_token_ids_sha256", "model_name", "resolved_model_revision",
                      "tokenizer_name", "resolved_tokenizer_revision", "prompting_policy", "generation_settings",
                      "parser_version", "scoring_version", "experiment_config_sha256")
_V2_REQUIRED = ("generated_token_ids_sha256", "raw_continuation_sha256", "actual_generation_settings",
                "actual_generation_settings_sha256", "requested_generation_settings_sha256", "record_sha256")


class CheckpointStore:
    def __init__(self, root: str | Path, experiment_id: str, config: dict, *, resume=True, overwrite=False,
                 lock: bool = True):
        if overwrite:
            raise ValueError("destructive overwrite is disabled; start a new experiment_id or retry a failed arm")
        self.root = Path(root) / experiment_id; self.root.mkdir(parents=True, exist_ok=True)
        self.experiment_id = experiment_id
        self.config_hash = digest(config); self.config_path = self.root / "run_config.json"
        if self.config_path.exists():
            old = json.loads(self.config_path.read_text(encoding="utf-8"))
            if old.get("config_sha256") != self.config_hash: raise ValueError("configuration mismatch; use a new experiment ID")
            if digest(old.get("config")) != old.get("config_sha256"):
                raise ValueError("run_config.json is internally inconsistent (stored config does not hash to config_sha256)")
            if not resume: raise FileExistsError("run exists and resume disabled")
        else: atomic_json(self.config_path, {"config": config, "config_sha256": self.config_hash})
        self.overwrite = False
        self._lock = RunLock(self.root, experiment_id) if lock else None
        if self._lock:
            self._lock.acquire()

    def close(self) -> None:
        if self._lock:
            self._lock.release()

    def __enter__(self): return self
    def __exit__(self, *exc): self.close()

    def arm_path(self, trial_id: str, arm: str): return self.root / "trials" / trial_id / f"{arm}.json"

    def _archive_attempt(self, path: Path, old: dict) -> Path:
        attempts = path.parent / "attempts"; attempts.mkdir(parents=True, exist_ok=True)
        n = len(list(attempts.glob(f"{path.stem}.attempt-*.json"))) + 1
        target = attempts / f"{path.stem}.attempt-{n:03d}.json"
        shutil.copy2(path, target)
        return target

    def save_arm(self, trial_id: str, arm: str, record: dict):
        path = self.arm_path(trial_id, arm)
        if path.exists():
            try: old = json.loads(path.read_text(encoding="utf-8"))
            except Exception as e: raise ValueError(f"corrupt checkpoint {path}") from e
            if old.get("intervention_hash") != record.get("intervention_hash"):
                raise ValueError("intervention manifest mismatch for existing trial arm")
            if old.get("status") == "complete": raise FileExistsError(f"completed arm already exists: {trial_id}/{arm}")
            self._archive_attempt(path, old)
        record = {k: v for k, v in record.items() if k != "record_sha256"}
        record["record_sha256"] = record_sha256(record)
        atomic_json(path, record)

    def _verify_integrity(self, value: dict, path: Path, decoder: Callable[[list[int]], str] | None) -> None:
        if "record_sha256" in value and record_sha256(value) != value["record_sha256"]:
            raise ValueError(f"record checksum mismatch (stored file was modified): {path}")
        if value.get("status") != "complete":
            return
        missing = [key for key in _COMPLETE_REQUIRED if key not in value]
        if missing: raise ValueError(f"completed checkpoint schema incomplete: {missing}")
        if not isinstance(value["raw_continuation"], str) or not isinstance(value["generated_token_ids"], list) or not isinstance(value["input_token_ids"], list):
            raise ValueError("completed checkpoint has invalid continuation/token-ID fields")
        if value.get("record_schema_version") != RECORD_SCHEMA_VERSION:
            return  # legacy record: record checksum (if present) is the only content guarantee
        missing = [key for key in _V2_REQUIRED if key not in value]
        if missing: raise ValueError(f"v2 checkpoint schema incomplete: {missing}")
        checks = {
            "input_token_ids_sha256": token_ids_sha256(value["input_token_ids"]),
            "generated_token_ids_sha256": token_ids_sha256(value["generated_token_ids"]),
            "raw_continuation_sha256": text_sha256(value["raw_continuation"]),
            "actual_generation_settings_sha256": settings_sha256(value["actual_generation_settings"]),
        }
        bad = sorted(k for k, v in checks.items() if value.get(k) != v)
        if bad:
            raise ValueError(f"stored content does not match its recorded hashes {bad}: {path}")
        if not all(isinstance(i, int) and i >= 0 for i in value["generated_token_ids"] + value["input_token_ids"]):
            raise ValueError("token ids must be non-negative integers")
        if decoder is not None and decoder(value["generated_token_ids"]) != value["raw_continuation"]:
            raise ValueError("raw_continuation is not the decoding of generated_token_ids")

    def load_arm(self, trial_id: str, arm: str, expected: dict | None = None,
                 decoder: Callable[[list[int]], str] | None = None):
        path = self.arm_path(trial_id, arm)
        if not path.exists(): return None
        try: value = json.loads(path.read_text(encoding="utf-8"))
        except Exception as e: raise ValueError(f"corrupt checkpoint {path}") from e
        if not isinstance(value, dict) or "status" not in value: raise ValueError(f"partial/corrupt checkpoint {path}")
        self._verify_integrity(value, path, decoder)
        if expected is not None:
            mismatches = {k: (value.get(k), v) for k, v in expected.items() if value.get(k) != v}
            if mismatches: raise ValueError(f"stale checkpoint metadata mismatch for {trial_id}/{arm}: {sorted(mismatches)}")
        return value

    def load_raw_for_rescoring(self, trial_id: str, arm: str, expected_generation: dict | None = None,
                               decoder: Callable[[list[int]], str] | None = None):
        """Read a validated raw completion while permitting new parser/scoring versions.

        This is deliberately separate from generation resume. It validates the
        immutable input/model/generation provenance, then returns preserved raw
        text for an intentional downstream rescoring pass.
        """
        value = self.load_arm(trial_id, arm, decoder=decoder)
        if value is None: return None
        if value.get("status") != "complete": raise ValueError("only complete raw generations can be rescored")
        expected_generation = expected_generation or {}
        excluded = {"parser_version", "scoring_version"}
        mismatches = {k: (value.get(k), v) for k, v in expected_generation.items() if k not in excluded and value.get(k) != v}
        if mismatches: raise ValueError(f"raw generation provenance mismatch for rescoring: {sorted(mismatches)}")
        return value
