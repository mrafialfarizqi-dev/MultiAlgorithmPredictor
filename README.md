# Aplikasi Prediksi & Clustering Machine Learning (Kelompok 8 - Kelas 3B)

Aplikasi web berbasis **Streamlit** yang mengimplementasikan 5 algoritma Machine Learning beserta seluruh dataset praktikum menggunakan parameter performa terbaik.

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
| **K-Means Clustering** | `IrisCluster.xlsx` | `K = 3` Cluster (Elbow & Silhouette) | `100% Data / Tanpa Split` (150) | Inertia = **6.9981** \| Silhouette = **0.5043** |

## Cara Menjalankan di Lokal
```bash
pip install -r requirements.txt
streamlit run app.py
```

## Struktur Proyek
```
app.py                  Titik masuk aplikasi, hanya mengatur urutan tampilan halaman
src/
  config.py             Pengaturan, daftar model (MODEL_REGISTRY), nilai default dan contoh data
  loaders.py            Memuat CSS, model .pkl, dan dataset
  sidebar.py            Pilihan algoritma dan dataset
  header.py             Judul dan ringkasan metrik model
  inputs.py             Form input fitur, tombol contoh data dan reset
  visualization.py      Grafik interaktif Plotly
  reference.py          Referensi dataset dan ringkasan performa model
  prediction/
    classification.py   KNN, Gaussian NB, Categorical NB
    regression.py       Linear Regression
    clustering.py       K-Means
assets/                 File CSS
models/                 Model hasil training (.pkl)
datasets/               Dataset
images/                 Gambar evaluasi training
notebooks/              Notebook pelatihan model
```
