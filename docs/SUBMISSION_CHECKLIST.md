# Checklist Pengumpulan

## Source code

- [ ] `backend/` lengkap dan dapat dijalankan.
- [ ] `frontend/` lengkap.
- [ ] `requirements.txt` tersedia.
- [ ] Model sudah diunduh atau petunjuk unduh disertakan.
- [ ] `pytest -q` lulus.

## Dataset

- [ ] Subset FER-2013 empat kelas sudah dimasukkan.
- [ ] Subset UTKFace per rentang usia sudah dimasukkan.
- [ ] `emotion_labels.csv` dan `age_labels.csv` terisi.
- [ ] Sumber dan lisensi dijelaskan.
- [ ] Tidak ada foto pribadi tanpa persetujuan.

## Evaluasi

- [ ] `results_emotion.csv` terisi.
- [ ] `results_age.csv` terisi.
- [ ] Accuracy, precision, recall, F1, confusion matrix dijelaskan.
- [ ] MAE usia dan akurasi rentang dijelaskan.

## Demo

- [ ] Kamera dapat dimulai dan dihentikan.
- [ ] Bounding box mengikuti posisi dan kemiringan kepala.
- [ ] Empat probabilitas emosi berubah saat ekspresi berubah.
- [ ] Estimasi usia tampil sebagai perkiraan.
- [ ] Respons JSON terlihat.
- [ ] API docs dapat dibuka.
- [ ] Video cadangan demo tersedia.
