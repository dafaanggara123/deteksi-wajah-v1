from __future__ import annotations

import argparse
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MODEL_DIR = ROOT / "models"

MODELS = {
    "yunet": {
        "filename": "face_detection_yunet_2023mar.onnx",
        "url": "https://huggingface.co/opencv/face_detection_yunet/resolve/main/face_detection_yunet_2023mar.onnx?download=true",
        "minimum_bytes": 200_000,
    },
    "emotion": {
        "filename": "facial_expression_recognition_mobilefacenet_2022july.onnx",
        "url": "https://huggingface.co/opencv/facial_expression_recognition/resolve/main/facial_expression_recognition_mobilefacenet_2022july.onnx?download=true",
        "minimum_bytes": 1_000_000,
    },
    "age_proto": {
        "filename": "age_deploy.prototxt",
        "url": "https://raw.githubusercontent.com/spmallick/learnopencv/master/AgeGender/age_deploy.prototxt",
        "minimum_bytes": 2_000,
    },
    "age_weights": {
        "filename": "age_net.caffemodel",
        "url": "https://raw.githubusercontent.com/eveningglow/age-and-gender-classification/5b60d9f8a8608cdbbcdaaa39bf28f351e8d8553b/model/age_net.caffemodel",
        "minimum_bytes": 40_000_000,
    },
}


def download(url: str, destination: Path, minimum_bytes: int, force: bool = False) -> None:
    if destination.exists() and destination.stat().st_size >= minimum_bytes and not force:
        print(f"[SKIP] {destination.name} sudah tersedia ({destination.stat().st_size:,} byte).")
        return

    destination.parent.mkdir(parents=True, exist_ok=True)
    temporary = destination.with_suffix(destination.suffix + ".part")
    headers = {"User-Agent": "FaceVision-Pro-Model-Downloader/3.0"}

    last_error: Exception | None = None
    for attempt in range(1, 4):
        try:
            print(f"[DOWNLOAD] {destination.name} — percobaan {attempt}/3")
            request = urllib.request.Request(url, headers=headers)
            with urllib.request.urlopen(request, timeout=90) as response, temporary.open("wb") as output:
                shutil.copyfileobj(response, output, length=1024 * 1024)
            size = temporary.stat().st_size
            with temporary.open("rb") as handle:
                prefix = handle.read(160).lower()
            if size < minimum_bytes or b"<html" in prefix or b"version https://git-lfs" in prefix:
                raise RuntimeError(f"File hasil unduhan tidak valid ({size:,} byte).")
            temporary.replace(destination)
            print(f"[OK] {destination.name} ({size:,} byte)")
            return
        except (urllib.error.URLError, TimeoutError, RuntimeError, OSError) as exc:
            last_error = exc
            temporary.unlink(missing_ok=True)
            if attempt < 3:
                time.sleep(attempt * 2)

    raise RuntimeError(f"Gagal mengunduh {destination.name}: {last_error}")


def main() -> int:
    parser = argparse.ArgumentParser(description="Mengunduh model resmi yang dipakai FaceVision Pro.")
    parser.add_argument("--force", action="store_true", help="Unduh ulang file yang sudah ada.")
    parser.add_argument("--skip-age", action="store_true", help="Lewati model usia yang berukuran sekitar 44 MB.")
    parser.add_argument("--only", choices=list(MODELS), help="Unduh satu model saja.")
    args = parser.parse_args()

    selected = [args.only] if args.only else list(MODELS)
    if args.skip_age:
        selected = [name for name in selected if not name.startswith("age_")]

    failures = []
    for name in selected:
        item = MODELS[name]
        try:
            download(item["url"], MODEL_DIR / item["filename"], item["minimum_bytes"], args.force)
        except RuntimeError as exc:
            failures.append(str(exc))
            print(f"[ERROR] {exc}", file=sys.stderr)

    print("\nStatus model:")
    for name, item in MODELS.items():
        path = MODEL_DIR / item["filename"]
        ready = path.exists() and path.stat().st_size >= item["minimum_bytes"]
        print(f"- {name:12s}: {'SIAP' if ready else 'BELUM ADA'} — {path.name}")

    if failures:
        print("\nBeberapa unduhan gagal. Periksa koneksi internet, lalu jalankan ulang script.", file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
