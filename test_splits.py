import csv
import tempfile
import unittest
from pathlib import Path
from check_splits import audit, CLASSES, SPLITS


class SplitTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.root = Path(tmp.name)
        self.rows = []
        for split in SPLITS:
            for label in CLASSES:
                path = f"{split}/{label}/one.jpg"
                (self.root / path).parent.mkdir(parents=True)
                (self.root / path).write_bytes(path.encode())
                self.rows.append([path, "patient-" + path, "lesion-" + path])

    def check(self):
        manifest = self.root / "manifest.csv"
        with manifest.open("w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["path", "patient_id", "lesion_id"])
            writer.writerows(self.rows)
        return audit(self.root, manifest)

    def test_disjoint(self):
        self.assertEqual(self.check(), 6)

    def test_overlap(self):
        for column in (1, 2):
            with self.subTest(column=column):
                original = self.rows[-1][column]
                self.rows[-1][column] = self.rows[0][column]
                with self.assertRaises(ValueError):
                    self.check()
                self.rows[-1][column] = original

    def test_duplicate_image(self):
        (self.root / self.rows[4][0]).write_bytes(self.rows[0][0].encode())
        with self.assertRaises(ValueError):
            self.check()

    def test_missing_manifest_row(self):
        self.rows.pop()
        with self.assertRaises(ValueError):
            self.check()
