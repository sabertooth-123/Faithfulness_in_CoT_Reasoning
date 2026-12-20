"""Run the CPU test suites and write a categorised ``test_results.txt``.

Categories: existing (pre-Phase-3B-final V2 tests), new (tests_v2/test_phase3b_final.py),
actual tokenizer (RealTokenizerTests: cached HF tokenizer, CPU), mock generation
(MockGenerationTests + CheckpointTests, fake model / MockBackend). No GPU.
"""
from __future__ import annotations

import io
import sys
import time
import unittest
from pathlib import Path

NEW_MODULE = "test_phase3b_final"
TOKENIZER_CLASSES = {"RealTokenizerTests"}
MOCK_GEN_CLASSES = {"MockGenerationTests", "CheckpointTests"}


class _Result(unittest.TextTestResult):
    def __init__(self, *a, **k):
        super().__init__(*a, **k)
        self.outcomes: list[tuple[str, str]] = []

    def addSuccess(self, test):
        super().addSuccess(test); self.outcomes.append((test.id(), "passed"))

    def addFailure(self, test, err):
        super().addFailure(test, err); self.outcomes.append((test.id(), "failed"))

    def addError(self, test, err):
        super().addError(test, err); self.outcomes.append((test.id(), "error"))

    def addSkip(self, test, reason):
        super().addSkip(test, reason); self.outcomes.append((test.id(), f"skipped: {reason}"))

    def addSubTest(self, test, subtest, err):
        super().addSubTest(test, subtest, err)
        if err is not None:
            self.outcomes.append((subtest.id(), "failed"))


def _category(test_id: str) -> str:
    parts = test_id.split(".")
    module = next((p for p in parts if p.startswith("test_")), "")
    cls = parts[-2] if len(parts) >= 2 else ""
    if module != NEW_MODULE:
        return "existing"
    if cls in TOKENIZER_CLASSES:
        return "actual_tokenizer"
    if cls in MOCK_GEN_CLASSES:
        return "mock_generation"
    return "new"


def main(out: str = "results_v2/phase_3b_final/test_results.txt") -> int:
    suite = unittest.defaultTestLoader.discover("tests_v2", pattern="test_*.py")
    stream = io.StringIO()
    t0 = time.time()
    runner = unittest.TextTestRunner(stream=stream, verbosity=2, resultclass=_Result)
    result = runner.run(suite)
    elapsed = time.time() - t0
    cats: dict[str, dict[str, int]] = {}
    for tid, outcome in result.outcomes:
        c = cats.setdefault(_category(tid), {"passed": 0, "failed": 0, "error": 0, "skipped": 0})
        key = "skipped" if outcome.startswith("skipped") else outcome
        c[key] += 1
    lines = ["Phase 3B final - CPU test results (no model weights loaded, no GPU inference)",
             f"interpreter: {sys.executable}", f"python: {sys.version.split()[0]}",
             f"command: {sys.executable} -m faithfulness_v2.experiment.phase3b_test_report",
             f"tests run: {result.testsRun}  failures: {len(result.failures)}  errors: {len(result.errors)}  "
             f"skipped: {len(result.skipped)}  elapsed: {elapsed:.1f}s", "",
             "By category (test methods; subtest failures counted separately):"]
    for name in ("existing", "new", "actual_tokenizer", "mock_generation"):
        c = cats.get(name, {"passed": 0, "failed": 0, "error": 0, "skipped": 0})
        lines.append(f"  {name:18s} passed={c['passed']:3d} failed={c['failed']} errors={c['error']} skipped={c['skipped']}")
    lines += ["", "Not run here: V1 experiment scripts under tests/ (they are GPU experiment drivers, not unit tests).",
              "", "=" * 78, "Verbose unittest output:", "", stream.getvalue()]
    Path(out).write_text("\n".join(lines), encoding="utf-8")
    print("\n".join(lines[:14]))
    return 0 if result.wasSuccessful() else 1


if __name__ == "__main__":
    raise SystemExit(main())
