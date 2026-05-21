# Orchid Genus Prediction (Static + TensorFlow.js)

Aplikasi klasifikasi genus anggrek (Coelogyne, Dendrobium, Oncidium, Phalaenopsis, Vanda)
yang berjalan **sepenuhnya di browser** dengan TensorFlow.js. Tidak ada backend, tidak ada
server inference, tidak ada API call — model dimuat sekali lalu prediksi di sisi klien.

```
.
├── gardener/              ← root web yang di-deploy
│   ├── index.html         ← halaman utama
│   ├── _headers           ← cache rules (Cloudflare Pages)
│   ├── model/             ← model TF.js (hasil convert_model.py)
│   ├── css/  js/  img/  lib/
├── convert_model.py       ← konversi .h5 → TF.js (sekali saja)
├── mlModelNew.h5          ← sumber model Keras
└── Readme.md
```

## 1. Konversi model (satu kali)

Model `.h5` (77 MB) dikuantisasi uint8 → **~19 MB** (4× lebih kecil, dampak akurasi
minimal). Dipecah jadi shard 4 MB supaya bisa di-cache parsial dan masuk batasan
file-size kebanyakan hosting gratis.

```powershell
# di Windows, dependency tfjs converter butuh trik karena flax/jax/tfdf
# tidak compile bersih di Windows
pip install "tensorflow==2.15.0" tensorflow-hub tf-keras pandas wurlitzer ydf
pip install --no-deps "tensorflowjs==4.17.0" tensorflow_decision_forests
python convert_model.py
```

Ganti `quantization_dtype_map` di `convert_model.py` jika ingin presisi berbeda:

| Mode | Argumen | Ukuran | Catatan |
|---|---|---|---|
| uint8 (default) | `{"uint8": "*"}` | ~19 MB | Default — paling ringan |
| float16 | `{"float16": "*"}` | ~36 MB | Trade-off paling seimbang |
| presisi penuh | (hapus argumen) | ~72 MB | Akurasi maksimal |

## 2. Jalankan lokal

```powershell
cd gardener
python -m http.server 8080
# buka http://localhost:8080/
```

Browser **tidak bisa** load model via `file://` karena CORS — harus lewat HTTP server.

### Caching otomatis

Setelah download pertama, model disimpan di **IndexedDB** browser (key
`indexeddb://orchid-model-v1`) dan dipakai ulang tanpa kena network. Buka halaman
lagi → langsung siap dalam <1 detik.

Kalau kamu men-_generate_ ulang model (mis. ganti quantization), naikkan
`MODEL_CACHE_KEY` di `index.html` (mis. ke `-v2`) supaya browser tidak pakai
versi lama.

## 3. Deploy gratis ke Cloudflare Pages (rekomendasi)

Kenapa Cloudflare Pages: **bandwidth unlimited gratis selamanya**, SSL otomatis,
CDN global, tidak ada cold start. Cocok untuk static + model 19 MB.

### Cara cepat (drag & drop)

1. Buka <https://dash.cloudflare.com/> → **Workers & Pages** → **Create** → **Pages** → **Upload assets**
2. Beri nama project (mis. `orchid-predict`)
3. Drag folder **`gardener/`** ke uploader
4. Klik **Deploy**. Selesai — kamu dapat URL `https://orchid-predict.pages.dev`

### Cara via Git (auto-deploy)

1. Push repo ini ke GitHub
2. Cloudflare Pages → **Connect to Git** → pilih repo
3. Build settings:
   - Framework preset: **None**
   - Build command: *(kosongkan)*
   - Build output directory: **`gardener`**
4. Deploy — setiap `git push` akan auto-deploy ulang

File `gardener/_headers` dan `gardener/_redirects` otomatis dikenali Cloudflare Pages.

## 4. Cara prediksi (referensi)

Preprocessing di browser mengikuti pipeline `main.py` Flask lama:

1. Resize gambar ke **416×416** (nearest neighbor — sama seperti default Keras `load_img`)
2. Cast `float32`, dibagi 255
3. Tambah batch dimension `[1, 416, 416, 3]`
4. `model.predict(...)` → `argmax` → map ke `CLASS_NAMES`

Jika confidence < 50%, ditampilkan peringatan "Unknown Genus" + tips foto.
