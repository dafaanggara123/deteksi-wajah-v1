# Arsitektur Sistem

```text
Webcam / upload gambar
        ↓
JavaScript membuat JPEG Blob (maks. lebar 640 px untuk realtime)
        ↓
POST /api/detect
        ↓
YuNet mendeteksi wajah + 5 landmark
        ↓
Landmark menghitung roll/yaw/pitch dan alignment wajah
        ↓
Model emosi → empat kategori aplikasi
Model umur → estimasi usia dan rentang
        ↓
Tracker per session melakukan smoothing box dan probabilitas emosi
        ↓
JSON → Canvas polygon/rotated box + panel statistik
```

## Responsifnya bounding box

Koordinat API mengacu pada `image_width` dan `image_height`. Frontend menghitung `scaleX` dan `scaleY` terhadap ukuran internal canvas. Jika video dicerminkan, koordinat X dan sudut rotasi dibalik hanya saat menggambar, sehingga label tetap terbaca.

## Empat kategori emosi

Model sumber menghasilkan tujuh ekspresi. Untuk kebutuhan tugas, probabilitas digabungkan secara transparan:

- angry + disgust → Marah
- happy + surprised → Senang
- neutral → Netral
- sad + fearful → Sedih

Respons JSON tetap menyertakan probabilitas mentah tujuh kelas agar proses dapat diaudit.
