# Model

Folder ini memuat model yang dipanggil oleh API.

| File | Fungsi | Status awal |
|---|---|---|
| `face_detection_yunet_2023mar.onnx` | Deteksi wajah + 5 landmark | Diunduh dengan script |
| `facial_expression_recognition_mobilefacenet_2022july.onnx` | Klasifikasi ekspresi | Diunduh dengan script |
| `age_deploy.prototxt` | Arsitektur model umur | Diunduh dengan script |
| `age_net.caffemodel` | Bobot model umur | Diunduh dengan script |
| `haarcascade_frontalface_default.xml` | Fallback deteksi wajah | Sudah disertakan |

Jalankan:

```bash
python scripts/download_models.py
```

Tanpa YuNet, aplikasi tetap dapat mendeteksi wajah menggunakan Haar Cascade, tetapi box tidak memiliki landmark/rotasi. Tanpa model emosi atau umur, API mengembalikan nilai `null`; aplikasi tidak membuat prediksi palsu.
