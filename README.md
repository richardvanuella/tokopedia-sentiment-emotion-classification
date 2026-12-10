# Analisis Sentimen dan Emosi Ulasan Tokopedia

Aplikasi web berbasis Streamlit untuk memprediksi sentimen dan emosi dari teks ulasan produk berbahasa Indonesia. Model menggunakan Logistic Regression dengan fitur TF-IDF dan prediksi emosi dibatasi mengikuti hasil sentimen.

## Fitur

- Menerima teks ulasan dan rating pelanggan opsional (1 sampai 5).
- Menampilkan prediksi sentimen (`Positive` atau `Negative`), emosi, dan confidence.
- Membatasi emosi berdasarkan sentimen: `Positive` menghasilkan `Happy` atau `Love`; `Negative` menghasilkan `Anger`, `Fear`, atau `Sadness`.
- Menandai hasil sebagai perlu ditinjau jika confidence keseluruhan di bawah 0,60 atau rating (1-2 atau 4-5) bertentangan dengan sentimen.
- Menampilkan teks setelah preprocessing.

Preprocessing meliputi pembersihan teks, normalisasi kata tidak baku, penghapusan stopword dengan mempertahankan kata negasi, dan stemming menggunakan Sastrawi.

## Persyaratan

- Python 3.10 atau lebih baru
- pip

## Menjalankan aplikasi

Dari direktori utama proyek, jalankan perintah berikut di PowerShell:

```powershell
py -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install streamlit numpy scikit-learn joblib Sastrawi
python -m streamlit run app.py
```

Jika PowerShell menolak aktivasi environment, jalankan aplikasi langsung melalui `\.venv\Scripts\python.exe -m streamlit run app.py` setelah instalasi dependensi selesai.

Streamlit akan menampilkan alamat lokal aplikasi di terminal (biasanya `http://localhost:8501`).

## Struktur proyek

```text
|-- app.py                         # Antarmuka Streamlit
|-- saved_models/
|   |-- model_sentimen.joblib      # Model prediksi sentimen
|   |-- model_emosi.joblib         # Model prediksi emosi
|   `-- evaluation_metrics.json   # Ringkasan evaluasi model
|-- training/
|   |-- hierarchical_prediction.py # Prediksi berjenjang dan pemuatan model
|   |-- ml_utils.py                # Preprocessing teks
|   |-- notebook.ipynb             # Notebook pelatihan dan evaluasi
|   `-- PRDECT-ID Dataset.csv      # Dataset pelatihan
`-- uji_coba/
    `-- uji_coba.ipynb             # Notebook uji coba
```

## Evaluasi

Evaluasi yang tersimpan di `saved_models/evaluation_metrics.json` menggunakan 5.141 baris setelah pembersihan konflik label, dengan 4.112 baris untuk train dan 1.029 untuk test. Hasil metode cascaded/hierarchical:

| Target | Accuracy | Macro F1 |
| --- | ---: | ---: |
| Sentimen | 0,9495 | 0,9493 |
| Emosi | 0,6375 | 0,6069 |

Nilai tersebut berasal dari evaluasi pada dataset yang digunakan saat pelatihan dan bukan jaminan kinerja pada setiap ulasan baru.

## Catatan

- Jalankan aplikasi dari root proyek agar `app.py` menemukan folder `training` dan `saved_models`.
- File model harus tersedia di `saved_models/`.
- Untuk melatih ulang model, buka `training/notebook.ipynb` dan pastikan dataset tersedia di folder `training/`. Notebook pelatihan mungkin memerlukan pustaka tambahan seperti pandas dan scikit-learn.
