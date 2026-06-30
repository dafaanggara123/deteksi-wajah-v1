from __future__ import annotations

import argparse
import csv
import re
import time
from pathlib import Path

import requests
from sklearn.metrics import accuracy_score, mean_absolute_error


def parse_age(path: Path) -> int | None:
    match = re.search(r"_(\d+)_\d+_\d+", path.name)
    if match:
        return int(match.group(1))
    first = re.match(r"^(\d+)_", path.name)
    return int(first.group(1)) if first else None


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluasi estimasi usia melalui endpoint API.")
    parser.add_argument("--dataset", type=Path, default=Path("dataset/age_test"))
    parser.add_argument("--api", default="http://127.0.0.1:8000/api/detect")
    parser.add_argument("--output", type=Path, default=Path("evaluation/results_age.csv"))
    args = parser.parse_args()

    rows, actual_ages, predicted_ages, actual_ranges, predicted_ranges = [], [], [], [], []
    for range_dir in sorted(path for path in args.dataset.iterdir() if path.is_dir()):
        actual_range = range_dir.name.replace("00-12", "0-12").replace("60-plus", "60+")
        for image_path in sorted(range_dir.glob("*")):
            if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
                continue
            actual_age = parse_age(image_path)
            if actual_age is None:
                continue
            start = time.perf_counter()
            with image_path.open("rb") as handle:
                response = requests.post(
                    args.api,
                    files={"file": (image_path.name, handle, "image/jpeg")},
                    data={"session_id": f"age-{image_path.stem}", "analyze_emotion": "false", "analyze_age": "true", "tracking": "false"},
                    timeout=60,
                )
            response.raise_for_status()
            data = response.json()
            face = data.get("faces", [{}])[0] if data.get("faces") else {}
            predicted_age = face.get("estimated_age")
            predicted_range = face.get("age_range") or "Tidak terdeteksi"
            if predicted_age is not None:
                actual_ages.append(actual_age); predicted_ages.append(predicted_age)
            actual_ranges.append(actual_range); predicted_ranges.append(predicted_range)
            rows.append({
                "filename": image_path.as_posix(),
                "actual_age": actual_age,
                "actual_range": actual_range,
                "predicted_age": predicted_age,
                "predicted_range": predicted_range,
                "absolute_error": abs(predicted_age - actual_age) if predicted_age is not None else None,
                "range_correct": predicted_range == actual_range,
                "latency_ms": round((time.perf_counter() - start) * 1000, 2),
            })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)

    print(f"MAE umur: {mean_absolute_error(actual_ages, predicted_ages):.2f} tahun" if actual_ages else "Tidak ada prediksi usia valid.")
    print(f"Akurasi rentang: {accuracy_score(actual_ranges, predicted_ranges):.4f}")
    print(f"Hasil: {args.output}")


if __name__ == "__main__":
    main()
