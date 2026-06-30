# Dokumentasi API Ringkas

## `GET /api/health`

Menampilkan status model. Jika `emotion.loaded` atau `age.loaded` bernilai `false`, jalankan `python scripts/download_models.py`.

## `POST /api/detect`

`multipart/form-data`:

- `file`: JPEG/PNG/WebP
- `session_id`: identitas sesi tracking
- `analyze_emotion`: `true`/`false`
- `analyze_age`: `true`/`false`
- `tracking`: `true` untuk webcam, `false` untuk gambar tunggal

Contoh respons:

```json
{
  "status": "success",
  "count": 1,
  "image_width": 640,
  "image_height": 360,
  "faces": [
    {
      "tracking_id": 1,
      "center_x": 320,
      "center_y": 180,
      "rotation_deg": -7.2,
      "emotion": "Senang",
      "emotion_confidence": 0.86,
      "estimated_age": 29,
      "age_range": "20-29"
    }
  ]
}
```

Dokumentasi interaktif tersedia pada `/docs`.
