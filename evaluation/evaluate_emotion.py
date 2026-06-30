from __future__ import annotations

import argparse
import csv
import time
from pathlib import Path

import requests
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix

MAP = {"angry": "Marah", "happy": "Senang", "neutral": "Netral", "sad": "Sedih"}


def main() -> None:
    parser = argparse.ArgumentParser(description="Evaluasi empat kelas emosi melalui endpoint API.")
    parser.add_argument("--dataset", type=Path, default=Path("dataset/emotion_test"))
    parser.add_argument("--api", default="http://127.0.0.1:8000/api/detect")
    parser.add_argument("--output", type=Path, default=Path("evaluation/results_emotion.csv"))
    args = parser.parse_args()

    rows, actual, predicted = [], [], []
    for label_en, label_id in MAP.items():
        for image_path in sorted((args.dataset / label_en).glob("*")):
            if image_path.suffix.lower() not in {".jpg", ".jpeg", ".png", ".webp"}:
                continue
            start = time.perf_counter()
            with image_path.open("rb") as handle:
                response = requests.post(
                    args.api,
                    files={"file": (image_path.name, handle, "image/jpeg")},
                    data={"session_id": f"eval-{image_path.stem}", "analyze_emotion": "true", "analyze_age": "false", "tracking": "false"},
                    timeout=60,
                )
            response.raise_for_status()
            data = response.json()
            face = data.get("faces", [{}])[0] if data.get("faces") else {}
            prediction = face.get("emotion") or "Tidak terdeteksi"
            actual.append(label_id)
            predicted.append(prediction)
            rows.append({
                "filename": image_path.as_posix(),
                "actual_emotion": label_id,
                "predicted_emotion": prediction,
                "confidence": face.get("emotion_confidence"),
                "correct": prediction == label_id,
                "latency_ms": round((time.perf_counter() - start) * 1000, 2),
            })

    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=rows[0].keys())
        writer.writeheader(); writer.writerows(rows)

    labels = list(MAP.values())
    print(f"Accuracy: {accuracy_score(actual, predicted):.4f}")
    print(classification_report(actual, predicted, labels=labels, zero_division=0))
    print("Confusion matrix:")
    print(confusion_matrix(actual, predicted, labels=labels))
    print(f"Hasil: {args.output}")


if __name__ == "__main__":
    main()
