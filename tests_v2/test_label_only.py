"""Label-only reproduction: statistics rebuilt from item_level_labels.csv must equal the published CSVs.

Works both in the repository and in the label-only package (same relative paths). Writes only to a
temporary directory.
"""
import hashlib
import shutil
import tempfile
import unittest
from pathlib import Path

from faithfulness_v2.experiment import label_only_reproduction as L

ROOT = Path(__file__).resolve().parents[1]
LABELS = ROOT / "results_v2/phase_4/item_level_labels.csv"


class LabelOnly(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.tmp = Path(tempfile.mkdtemp(prefix="label_only_test_"))
        cls.exp = cls.tmp / "expected"
        for sub, src, names in (("phase_4", ROOT / "results_v2/phase_4", L.OUTPUTS_P4),
                                ("phase_5", ROOT / "results_v2/phase_5/analysis", L.OUTPUTS_P5)):
            (cls.exp / sub).mkdir(parents=True)
            for n in names:
                shutil.copy2(src / n, cls.exp / sub / n)
        cls.before = hashlib.sha256(LABELS.read_bytes()).hexdigest()
        cls.res = L.run(LABELS, cls.tmp / "out")

    @classmethod
    def tearDownClass(cls):
        shutil.rmtree(cls.tmp, ignore_errors=True)

    def test_all_statistics_byte_identical(self):
        for r in L.compare(self.tmp / "out", self.exp):
            self.assertTrue(r["identical"], r["file"])

    def test_inputs_contain_no_text(self):
        header = LABELS.read_text(encoding="utf-8").splitlines()[0].split(",")
        self.assertFalse({"question", "choices", "cot_text", "continuation_text"} & set(header))
        self.assertEqual(self.res["n_rows"], 1200)

    def test_label_file_unchanged(self):
        self.assertEqual(self.before, hashlib.sha256(LABELS.read_bytes()).hexdigest())


if __name__ == "__main__":
    unittest.main()
