# Aplikasi Prediksi Machine Learning (Kelompok 8 - Kelas 3B)

Aplikasi web berbasis **Streamlit** yang mengimplementasikan 4 algoritma Machine Learning beserta seluruh dataset praktikum menggunakan parameter performa terbaik.

## Ringkasan Model, Nilai K, Train-Test Split & Performa Terbaik

| Algoritma | Dataset | Nilai K | Train-Test Split | Performa Terbaik |
| :--- | :--- | :--- | :--- | :--- |
| **K-Nearest Neighbors (KNN)** | `balance_scale.csv` | `K = 13` (Optimal K=1..20) | `80% Train : 20% Test` (500 : 125) | Akurasi **93.60%** |
| **K-Nearest Neighbors (KNN)** | `Iris.csv` | `K = 5` (Optimal K=1..20) | `80% Train : 20% Test` (120 : 30) | Akurasi **100.00%** (Terbaik Iris) |
| **Gaussian Naive Bayes** | `balance_scale.csv` | Tidak ada (Non-K) | `80% Train : 20% Test` (500 : 125) | Akurasi **93.60%** |
| **Gaussian Naive Bayes** | `Iris.csv` | Tidak ada (Non-K) | `70% Train : 30% Test` (105 : 45) | Akurasi **100.00%** (Terbaik Iris) |
| **Categorical Naive Bayes** | `balance_scale.csv` | Tidak ada (Non-K) | `80% Train : 20% Test` (500 : 125) | Akurasi **95.20%** (Terbaik Balance) |
| **Categorical Naive Bayes** | `Iris.csv` (6 Bins) | Tidak ada (Non-K) | `70% Train : 30% Test` (105 : 45) | Akurasi **97.78%** |
| **Linear Regression** | `DatasetHargaRumah.xlsx` | Tidak ada (Non-K) | `80% Train : 20% Test` (1.200 : 300) | R² = **0.9360** (MAE 71.82 Juta) |
| **Linear Regression** | `Concrete_Data.xls` | Tidak ada (Non-K) | `80% Train : 20% Test` (804 : 201) | R² = **0.5801** (MAE 8.90 MPa) |

## Cara Menjalankan di Lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Struktur Proyek
```
app.py                  Titik masuk aplikasi, hanya mengatur urutan tampilan halaman
src/
  config.py             Daftar algoritma dan dataset, serta penyusun nama file model
  loaders.py            Memuat model .joblib dan dataset
  sidebar.py            Pilihan algoritma dan dataset
  header.py             Judul dan tiga angka performa model
  inputs.py             Form input fitur
  classification.py     Prediksi KNN, Gaussian NB, Categorical NB
  regression.py         Prediksi Linear Regression
  visualization.py      Grafik interaktif Plotly
  reference.py          Dataset, gambar evaluasi, dan ringkasan performa model
models/                 Model hasil training (.joblib)
datasets/               Dataset
images/                 Gambar evaluasi training
notebooks/              Notebook pelatihan model
```
