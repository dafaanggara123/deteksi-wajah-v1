from __future__ import annotations

import argparse
import csv
import random
import shutil
from pathlib import Path

CLASSES = ("angry", "happy", "neutral", "sad")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}


def locate_class_folder(source: Path, label: str) -> Path:
    candidates = [
        source / label,
        source / "test" / label,
        source / "train" / label,
    ]
    for candidate in candidates:
        if candidate.is_dir():
            return candidate
    raise FileNotFoundError(f"Folder kelas '{label}' tidak ditemukan di {source}.")


def main() -> None:
    parser = argparse.ArgumentParser(description="Membuat subset seimbang FER-2013 empat kelas.")
    parser.add_argument("source", type=Path, help="Folder hasil ekstraksi FER-2013.")
    parser.add_argument("--output", type=Path, default=Path("dataset/emotion_test"))
    parser.add_argument("--samples-per-class", type=int, default=100)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    rng = random.Random(args.seed)
    rows = []
    for label in CLASSES:
        class_dir = locate_class_folder(args.source, label)
        files = sorted(path for path in class_dir.rglob("*") if path.suffix.lower() in IMAGE_SUFFIXES)
        if len(files) < args.samples_per_class:
            raise ValueError(f"Kelas {label} hanya memiliki {len(files)} gambar; diminta {args.samples_per_class}.")
        selected = rng.sample(files, args.samples_per_class)
        output_dir = args.output / label
        output_dir.mkdir(parents=True, exist_ok=True)
        for index, source_file in enumerate(selected, start=1):
            destination = output_dir / f"{label}_{index:04d}{source_file.suffix.lower()}"
            shutil.copy2(source_file, destination)
            rows.append({
                "filename": destination.as_posix(),
                "actual_emotion": label,
                "source": "FER-2013",
                "split": "test",
            })

    labels_path = args.output.parent / "emotion_labels.csv"
    with labels_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Subset selesai: {len(rows)} gambar. Label: {labels_path}")


if __name__ == "__main__":
    main()
