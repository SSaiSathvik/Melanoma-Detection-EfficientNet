"""Audit local image splits for exact copies and repeated patient or lesion IDs."""
import argparse
import csv
import hashlib
from pathlib import Path

SPLITS = ("train", "val", "test")
CLASSES = ("Melanoma", "Non Melanoma")
EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".gif"}


def audit(root, manifest):
    with manifest.open(encoding="utf-8-sig", newline="") as f:
        rows = {}
        for row in csv.DictReader(f):
            key = row["path"].strip()
            ids = (row["patient_id"].strip(), row["lesion_id"].strip())
            if key in rows or not all(ids):
                raise ValueError("Duplicate path or missing grouping identifier")
            rows[key] = ids
    seen, files = {}, set()
    for split in SPLITS:
        for label in CLASSES:
            folder = root / split / label
            items = [p for p in folder.rglob("*") if p.is_file() and p.suffix.lower() in EXTENSIONS]
            if not items:
                raise ValueError(f"Empty class in {split}")
            for p in items:
                key = p.relative_to(root).as_posix()
                if key not in rows:
                    raise ValueError("Image absent from manifest")
                files.add(key)
                digest = hashlib.sha256(p.read_bytes()).hexdigest()
                for field, value in zip(("patient", "lesion", "file"), (*rows[key], digest)):
                    previous = seen.setdefault((field, value), split)
                    if previous != split:
                        raise ValueError(f"Repeated {field} across {previous} and {split}")
    if files != set(rows):
        raise ValueError("Manifest contains unmatched paths")
    return len(files)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("root", type=Path)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    print(audit(args.root, args.manifest), "files checked. No overlap found by these checks.")
