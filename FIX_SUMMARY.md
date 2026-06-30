# Ringkasan Perbaikan

Versi ini memperbaiki fitur **Uji Satu Gambar melalui API** dan menambahkan ekspor hasil.

## Perubahan

- Menambahkan tombol **Unduh Hasil Prediksi**.
- Menambahkan tombol **Unduh JSON**.
- Tombol aktif otomatis hanya setelah API berhasil memproses gambar.
- Hasil gambar unduhan berisi gambar asli, polygon/rotated bounding box, emosi, confidence, dan rentang usia.
- Gambar tanpa wajah tetap dapat diunduh dengan keterangan yang sesuai.
- Validasi file JPG, PNG, WebP, maksimal 8 MB.
- Memperbaiki pengelolaan Blob URL agar pratinjau tetap tersedia saat proses unduh.
- Memperbaiki `z-index` dan `pointer-events` agar canvas tidak menutupi tombol.
- Menambahkan status upload yang mudah dipahami.
- Memisahkan data upload dari state deteksi webcam agar kedua mode tidak saling mengganggu.
- Menambahkan pengujian frontend untuk memastikan tombol dan event listener tersedia.

## Hasil pemeriksaan

- `node --check frontend/js/app.js`: lulus.
- `pytest -q`: 8 pengujian lulus.
- `python scripts/verify_project.py`: struktur utama lengkap.
- `/api/health`: seluruh model siap.


## Perbaikan pratinjau gambar upload

- Pratinjau gambar kini memakai Data URL melalui FileReader agar tidak bergantung pada masa hidup Object URL.
- Penantian pemuatan gambar dibuat bebas race condition dengan pemeriksaan `complete` dan `naturalWidth`.
- Lapisan gambar, canvas deteksi, dan placeholder diberi urutan z-index yang eksplisit.
- Canvas overlay dipastikan transparan sehingga tidak menutupi gambar dengan warna hitam.
- Asset CSS/JavaScript diberi versi query agar browser tidak memakai cache lama.
