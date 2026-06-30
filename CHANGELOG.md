# Changelog

## 3.0.0

- Mengganti arsitektur utama Haar-only dengan YuNet + lima landmark.
- Menambahkan rotated polygon yang mengikuti head roll.
- Menambahkan tracking dan smoothing per session.
- Menambahkan klasifikasi empat kategori emosi dengan probabilitas transparan.
- Menambahkan estimasi rentang usia dengan cadence untuk mengurangi latency.
- Memisahkan capture canvas dan overlay canvas.
- Memperbaiki scaling, mirror, `object-fit`, FPS aktual, serta pencegahan request bertumpuk.
- Menambahkan dataset preparation, evaluation scripts, tests, dokumentasi, dan UI baru.
## 3.1.0

- Menambahkan tombol **Unduh Hasil Prediksi** pada mode uji satu gambar.
- Menambahkan tombol **Unduh JSON** untuk respons API.
- Memperbaiki state tombol agar aktif hanya setelah respons API berhasil.
- Memperbaiki validasi JPG/PNG/WebP dan ukuran maksimum 8 MB.
- Memperbaiki z-index/pointer-events agar tombol tidak tertutup canvas preview.
- Menambahkan status proses upload dan pengujian frontend statis.

