# FaceVision Pro 3.0

Aplikasi **deteksi wajah realtime berbasis web dengan model yang dibungkus sebagai FastAPI**. Proyek ini dikembangkan dari versi Haar Cascade menjadi pipeline yang lebih lengkap: YuNet untuk deteksi dan landmark, rotated bounding box yang mengikuti kemiringan kepala, klasifikasi empat kategori emosi, estimasi rentang usia, tracking/smoothing, respons JSON langsung, upload gambar, script dataset, serta evaluasi.

## Fitur

- Webcam realtime melalui browser.
- API model terpisah (`POST /api/detect`).
- YuNet dengan lima landmark untuk posisi dan arah wajah.
- Bounding polygon/rotated box mengikuti pergerakan, ukuran, dan head roll.
- Estimasi yaw dan pitch dari landmark untuk informasi arah kepala.
- Empat kategori emosi: Senang, Sedih, Netral, Marah.
- Estimasi umur dan rentang usia.
- Smoothing posisi box dan probabilitas emosi per session.
- Tidak ada request bertumpuk; hanya satu request aktif.
- Latency API, inferensi, FPS aktual, dan frame selesai diproses.
- Panel response JSON dan debug koordinat.
- Upload satu gambar sebagai mode uji.
- Unduh gambar hasil prediksi lengkap dengan bounding box/label serta respons JSON.
- Dataset FER-2013/UTKFace disiapkan melalui script reproducible.
- Evaluasi accuracy, precision, recall, F1, confusion matrix, MAE umur, dan akurasi rentang.
- Tidak menyimpan frame webcam otomatis.
- Tidak menggunakan hasil acak atau hard-coded.

## Struktur

```text
facevision_pro_complete/
├── app.py
├── backend/
│   ├── main.py
│   ├── config.py
│   ├── schemas.py
│   └── services/
│       ├── face_detector.py
│       ├── emotion_predictor.py
│       ├── age_predictor.py
│       ├── tracking.py
│       └── pipeline.py
├── frontend/
│   ├── index.html
│   ├── css/styles.css
│   └── js/app.js
├── models/
├── dataset/
├── scripts/
├── evaluation/
├── tests/
├── docs/
└── requirements.txt
```

## Persyaratan

- Windows 10/11, Linux, atau macOS.
- Python **3.10–3.12** direkomendasikan.
- Google Chrome/Edge/Firefox modern.
- Internet diperlukan satu kali untuk mengunduh model.

## Instalasi Windows

Cara otomatis:

```bat
setup.bat
```

Cara manual:

```powershell
python -m venv .venv
.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
python scripts\download_models.py
python scripts\verify_project.py
```

Model umur sekitar 44 MB. Untuk mengunduh detektor dan emosi saja:

```powershell
python scripts\download_models.py --skip-age
```

## Menjalankan

```powershell
.venv\Scripts\Activate.ps1
python app.py
```

Buka:

- Aplikasi: `http://127.0.0.1:8000`
- Dokumentasi API: `http://127.0.0.1:8000/docs`
- Status model: `http://127.0.0.1:8000/api/health`

## Cara kerja

1. Browser mengambil webcam.
2. Frame diperkecil ke lebar maksimal 640 piksel untuk mengurangi latency.
3. Frame dikirim sebagai `multipart/form-data`.
4. YuNet menghasilkan bounding box, confidence, dan lima landmark.
5. Garis mata menentukan head roll; landmark juga memberikan estimasi yaw/pitch.
6. Wajah disejajarkan menjadi 112×112 sebelum inferensi emosi.
7. Model umur dipanggil lebih jarang dan hasilnya dicache pada track.
8. Tracker mencocokkan wajah antar-frame dan menghaluskan box/probabilitas.
9. Frontend menskalakan koordinat API ke ukuran canvas dan menangani mirror.

## Model belum tersedia

Aplikasi sengaja **tidak memalsukan output**. Jika model emosi atau usia belum diunduh:

- deteksi wajah masih dapat bekerja dengan Haar fallback;
- emosi/usia akan tampil “belum tersedia”;
- `/api/health` memberi petunjuk unduhan.

Jalankan kembali:

```bash
python scripts/download_models.py
```

## Dataset yang dikirim kepada dosen

Paket proyek menyediakan struktur dan script. Untuk pengumpulan akhir, isi:

- `dataset/emotion_test/`: subset FER-2013 empat kelas, contoh 100 gambar per kelas;
- `dataset/age_test/`: subset UTKFace, contoh 50 gambar per rentang;
- `dataset/emotion_labels.csv` dan `dataset/age_labels.csv`;
- `evaluation/results_emotion.csv` dan `evaluation/results_age.csv`.

Lihat `dataset/README.md`.

## Evaluasi

Jalankan server, kemudian:

```bash
python evaluation/evaluate_emotion.py
python evaluation/evaluate_age.py
```

## Testing

```bash
pytest -q
```

## Batasan ilmiah

- Ekspresi visual tidak sama dengan keadaan psikologis seseorang.
- Estimasi umur dapat meleset, terutama pada pencahayaan buruk, occlusion, dan sudut ekstrem.
- Roll mengikuti kemiringan dua dimensi. Yaw/pitch yang dikirim adalah estimasi berbasis lima landmark, bukan sistem motion capture 3D.
- Model sumber emosi memiliki tujuh kelas; aplikasi mengagregasikannya menjadi empat kelas dan tetap menyertakan probabilitas mentah.

## Pembagian tugas tiga anggota

1. Backend/model/API dan optimasi inferensi.
2. Frontend webcam, canvas, respons JSON, dan UI.
3. Dataset, evaluasi, dokumentasi, dan pengujian.
