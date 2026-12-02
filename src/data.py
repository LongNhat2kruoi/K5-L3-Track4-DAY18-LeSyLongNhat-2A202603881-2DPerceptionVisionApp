"""Dataset discovery and reproducible split for TrashNet plus personal photos."""
from __future__ import annotations

import csv
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
IMAGE_ROOT = ROOT / "data/raw/trashnet/dataset-resized"
SPLIT_FILE = ROOT / "data/splits.csv"
CLASSES = ("metal", "paper", "plastic")
EXTENSIONS = {".jpg", ".jpeg", ".png"}


def create_split(seed: int = 18) -> list[dict[str, str]]:
    """Create 70/15/15 stratified split. TrashNet supplies no source/session IDs."""
    rng = random.Random(seed)
    rows: list[dict[str, str]] = []
    for label in CLASSES:
        images = sorted(p for p in (IMAGE_ROOT / label).iterdir() if p.suffix.lower() in EXTENSIONS)
        rng.shuffle(images)
        n = len(images)
        n_train, n_val = int(n * 0.70), int(n * 0.15)
        for i, image in enumerate(images):
            split = "train" if i < n_train else "val" if i < n_train + n_val else "test"
            rows.append({"path": image.relative_to(ROOT).as_posix(), "label": label,
                         "split": split, "source": "trashnet"})
    # Personal images were captured in one session. Keep that source group in
    # train so neither photo leaks into validation or the held-out test split.
    own_root = ROOT / "data/own"
    for label in CLASSES:
        class_dir = own_root / label
        if class_dir.exists():
            for image in sorted(p for p in class_dir.iterdir() if p.suffix.lower() in EXTENSIONS):
                rows.append({"path": image.relative_to(ROOT).as_posix(), "label": label,
                             "split": "train", "source": "own-photo-session-1"})
    SPLIT_FILE.parent.mkdir(parents=True, exist_ok=True)
    with SPLIT_FILE.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=["path", "label", "split", "source"])
        writer.writeheader()
        writer.writerows(sorted(rows, key=lambda r: (r["split"], r["label"], r["path"])))
    return rows


def read_split() -> list[dict[str, str]]:
    if not SPLIT_FILE.exists():
        return create_split()
    with SPLIT_FILE.open(newline="", encoding="utf-8") as f:
        return list(csv.DictReader(f))
