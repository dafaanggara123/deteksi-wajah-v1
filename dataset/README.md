# Sistem Dataset

Dataset di proyek ini digunakan **untuk evaluasi**, bukan diunggah melalui halaman realtime dan bukan dikumpulkan otomatis dari webcam.

## 1. Dataset emosi

Sumber yang disarankan: FER-2013. Empat kelas yang dipakai:

- `angry` → Marah
- `happy` → Senang
- `neutral` → Netral
- `sad` → Sedih

Struktur:

```text
emotion_test/
├── angry/
├── happy/
├── neutral/
└── sad/
```

Siapkan subset seimbang, misalnya 100 gambar per kelas:

```bash
python scripts/prepare_fer2013_subset.py D:\dataset\fer2013 --samples-per-class 100
```

Script membuat `dataset/emotion_labels.csv`.

## 2. Dataset umur

Sumber yang disarankan: UTKFace. Umur dibaca dari angka pertama pada nama file dan dikelompokkan menjadi:

`0-12`, `13-19`, `20-29`, `30-39`, `40-49`, `50-59`, dan `60+`.

```bash
python scripts/prepare_utkface_subset.py D:\dataset\UTKFace --samples-per-range 50
```

Script membuat `dataset/age_labels.csv`.

## 3. Mengapa file dataset penuh tidak disertakan?

Dataset publik dapat berukuran besar dan memiliki ketentuan redistribusi. Repository menyertakan struktur folder, script persiapan, template label, serta sampel non-evaluasi. Saat pengumpulan kepada dosen, sertakan subset yang benar-benar diuji apabila lisensinya mengizinkan, atau sertakan tautan sumber dan hasil evaluasi.

## 4. Privasi

Foto anggota kelompok hanya boleh ditambahkan dengan persetujuan. Gunakan kode anonim seperti `subjek_01`, jangan nama lengkap. Webcam tidak menyimpan frame secara otomatis.
