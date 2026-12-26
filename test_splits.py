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


class PreparationTests(unittest.TestCase):
    def test_train_only_split(self):
        from prepare import prepare, verify_counts, validation_count
        self.assertEqual(validation_count(14439), 2166)
        with self.assertRaises(ValueError):
            verify_counts(85, 20)
        with tempfile.TemporaryDirectory() as tmp:
            source = Path(tmp) / "source"
            source.mkdir()
            with (source / "manifest.csv").open("w", newline="") as f:
                writer = csv.writer(f)
                writer.writerow(["path", "patient_id", "lesion_id"])
                for i in range(110):
                    split = "train" if i < 100 else "test"
                    path = f"{split}/{CLASSES[i % 2]}/{i}.jpg"
                    (source / path).parent.mkdir(parents=True, exist_ok=True)
                    (source / path).write_bytes(str(i).encode())
                    writer.writerow([path, i // 2 if i < 40 else i, i])
            a, b = Path(tmp) / "a", Path(tmp) / "b"
            for output in (a, b):
                self.assertEqual(prepare(source, output), (85, 15, 10))
                for file in (source / "test").rglob("*.jpg"):
                    self.assertEqual(file.read_bytes(), (output / file.relative_to(source)).read_bytes())
            self.assertEqual((a / "manifest.csv").read_bytes(), (b / "manifest.csv").read_bytes())
            with self.assertRaises(ValueError):
                prepare(source, a)
