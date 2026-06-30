from __future__ import annotations

import importlib.util
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
REQUIRED = [
    "backend/main.py",
    "frontend/index.html",
    "frontend/css/styles.css",
    "frontend/js/app.js",
    "models/haarcascade_frontalface_default.xml",
    "dataset/README.md",
    "requirements.txt",
    "README.md",
]

print("Pemeriksaan struktur proyek")
missing = []
for relative in REQUIRED:
    exists = (ROOT / relative).exists()
    print(f"- {'OK' if exists else 'MISSING'} {relative}")
    if not exists:
        missing.append(relative)

print("\nPemeriksaan library")
for package in ("fastapi", "uvicorn", "cv2", "numpy", "multipart"):
    print(f"- {'OK' if importlib.util.find_spec(package) else 'MISSING'} {package}")

if missing:
    raise SystemExit(f"Struktur belum lengkap: {missing}")
print("\nStruktur utama lengkap.")
