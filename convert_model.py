"""
Konversi mlModelNew.h5 (Keras) ke format TensorFlow.js Layers Model.

Jalankan sekali sebelum membuka index1.html:
    pip install tensorflow==2.15.0 tensorflow-hub tf-keras pandas wurlitzer ydf
    pip install --no-deps tensorflowjs==4.17.0 tensorflow_decision_forests
    python convert_model.py

Output: gardener/model/model.json + group1-shard*.bin
"""

import os
import sys
import types

# tensorflow_decision_forests memuat native .so yang TIDAK tersedia di Windows.
# Untuk konversi Keras .h5 ke TF.js Layers Model, tfdf tidak benar-benar dipakai —
# hanya di-import di level modul di tf_saved_model_conversion_v2. Kita pasangkan
# modul tiruan sebelum mengimpor tensorflowjs supaya rangkaian import berhasil.
fake_tfdf = types.ModuleType("tensorflow_decision_forests")
fake_tfdf.keras = types.ModuleType("tensorflow_decision_forests.keras")
sys.modules.setdefault("tensorflow_decision_forests", fake_tfdf)
sys.modules.setdefault("tensorflow_decision_forests.keras", fake_tfdf.keras)

# jax / jax2tf hanya dipakai jalur konversi JAX. Bikin tiruan supaya import jalan.
fake_jax = types.ModuleType("jax")
fake_jax.experimental = types.ModuleType("jax.experimental")
fake_jax.experimental.jax2tf = types.ModuleType("jax.experimental.jax2tf")
sys.modules.setdefault("jax", fake_jax)
sys.modules.setdefault("jax.experimental", fake_jax.experimental)
sys.modules.setdefault("jax.experimental.jax2tf", fake_jax.experimental.jax2tf)

import tensorflowjs as tfjs  # noqa: E402
from tensorflow import keras  # noqa: E402

H5_PATH = "mlModelNew.h5"
OUT_DIR = os.path.join("gardener", "model")

if not os.path.exists(H5_PATH):
    raise FileNotFoundError(f"{H5_PATH} tidak ditemukan di direktori ini.")

os.makedirs(OUT_DIR, exist_ok=True)

print(f"Memuat {H5_PATH} ...")
model = keras.models.load_model(H5_PATH)

print(f"Konversi ke TensorFlow.js Layers Model di {OUT_DIR}/ ...")
# uint8 quantization: ukuran model ~4x lebih kecil (~18 MB) dengan dampak
# akurasi minimal. Ganti ke 'float16' (~36 MB) jika akurasi kritis,
# atau hapus argumen kalau ingin presisi penuh (~72 MB).
tfjs.converters.save_keras_model(
    model,
    OUT_DIR,
    quantization_dtype_map={"uint8": "*"},
)

print("Selesai. Buka gardener/index1.html lewat HTTP server (lihat README).")
