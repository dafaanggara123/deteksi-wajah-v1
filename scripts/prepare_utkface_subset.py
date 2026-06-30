from __future__ import annotations

import argparse
import csv
import random
import re
import shutil
from collections import defaultdict
from pathlib import Path

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
RANGES = ("00-12", "13-19", "20-29", "30-39", "40-49", "50-59", "60-plus")


def age_range(age: int) -> str:
    if age <= 12: return "00-12"
    if age <= 19: return "13-19"
    if age <= 29: return "20-29"
    if age <= 39: return "30-39"
    if age <= 49: return "40-49"
    if age <= 59: return "50-59"
    return "60-plus"


def parse_age(path: Path) -> int | None:
    match = re.match(r"^(\d+)_", path.name)
    return int(match.group(1)) if match else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Membuat subset UTKFace yang seimbang per rentang usia.")
    parser.add_argument("source", type=Path, help="Folder gambar UTKFace.")
    parser.add_argument("--output", type=Path, default=Path("dataset/age_test"))
    parser.add_argument("--samples-per-range", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    grouped = defaultdict(list)
    for path in args.source.rglob("*"):
        if path.suffix.lower() not in IMAGE_SUFFIXES:
            continue
        age = parse_age(path)
        if age is not None and 0 <= age <= 116:
            grouped[age_range(age)].append((path, age))

    rng = random.Random(args.seed)
    rows = []
    for label in RANGES:
        items = grouped[label]
        if len(items) < args.samples_per_range:
            raise ValueError(f"Rentang {label} hanya memiliki {len(items)} gambar; diminta {args.samples_per_range}.")
        output_dir = args.output / label
        output_dir.mkdir(parents=True, exist_ok=True)
        for index, (source_file, actual_age) in enumerate(rng.sample(items, args.samples_per_range), start=1):
            destination = output_dir / f"{label}_{index:04d}_{source_file.name}"
            shutil.copy2(source_file, destination)
            rows.append({
                "filename": destination.as_posix(),
                "actual_age": actual_age,
                "actual_age_range": label.replace("00-12", "0-12").replace("60-plus", "60+"),
                "source": "UTKFace",
                "split": "test",
            })

    labels_path = args.output.parent / "age_labels.csv"
    with labels_path.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader()
        writer.writerows(rows)
    print(f"Subset selesai: {len(rows)} gambar. Label: {labels_path}")


if __name__ == "__main__":
    main()
