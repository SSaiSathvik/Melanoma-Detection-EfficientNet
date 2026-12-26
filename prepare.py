"""Build a reproducible 85/15 split from the training pool only."""
import argparse
import csv
import random
import shutil
import tempfile
from collections import defaultdict
from pathlib import Path

from check_splits import audit, CLASSES, EXTENSIONS


def validation_count(total):
    return (15 * total + 50) // 100


def verify_counts(train, val):
    if not train or not val or val != validation_count(train + val):
        raise ValueError("Expected 15% validation from the training pool. Run prepare.py.")


def select_validation(rows):
    groups = defaultdict(list)
    for path, patient, lesion in rows:
        if path.startswith("train/"):
            groups[patient].append(path)
    target = validation_count(sum(map(len, groups.values())))
    # Keep patients together and use the same split across all backbones.
    patients = sorted(groups)
    rng = random.Random(42)
    for _ in range(100):
        rng.shuffle(patients)
        selected = set()
        for patient in patients:
            paths = groups[patient]
            if len(selected) + len(paths) <= target:
                selected.update(paths)
            if len(selected) == target:
                break
        if len(selected) == target and all(
            {p.split("/")[1] for paths in groups.values() for p in paths
             if (p in selected) == inside} == set(CLASSES) for inside in (True, False)
        ):
            return selected
    raise ValueError("Could not form a patient-grouped 15% split with both classes")


def prepare(source, destination):
    source, destination = source.resolve(), destination.resolve()
    if destination.exists() or source in destination.parents:
        raise ValueError("Choose a new destination outside the source folder")
    with (source / "manifest.csv").open(encoding="utf-8-sig", newline="") as f:
        rows = [(r["path"], r["patient_id"].strip(), r["lesion_id"].strip())
                for r in csv.DictReader(f)]
    files = {p.relative_to(source).as_posix() for p in source.rglob("*")
             if p.is_file() and p.suffix.lower() in EXTENSIONS}
    if len(files) != len(rows) or files != {row[0] for row in rows}:
        raise ValueError("Source manifest must list every image exactly once")
    for path, patient, lesion in rows:
        parts = path.split("/")
        if (len(parts) < 3 or parts[0] not in ("train", "test")
                or parts[1] not in CLASSES or not patient or not lesion):
            raise ValueError("Invalid split, class or grouping identifier")
    val = select_validation(rows)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        root = Path(tmp) / "prepared"
        root.mkdir()
        manifest = root / "manifest.csv"
        with manifest.open("w", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow(["path", "patient_id", "lesion_id"])
            for path, patient, lesion in rows:
                key = "val/" + path[6:] if path in val else path
                (root / key).parent.mkdir(parents=True, exist_ok=True)
                shutil.copyfile(source / path, root / key)
                writer.writerow([key, patient, lesion])
        audit(root, manifest)
        root.rename(destination)
    test = sum(p.startswith("test/") for p in files)
    return len(rows) - len(val) - test, len(val), test


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("destination", type=Path)
    args = parser.parse_args()
    print("Train, validation, test:", prepare(args.source, args.destination))
