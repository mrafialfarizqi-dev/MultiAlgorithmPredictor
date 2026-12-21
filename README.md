# Aplikasi Prediksi Machine Learning (Kelompok 8 - Kelas 3B)

Aplikasi web berbasis **Streamlit** yang mengimplementasikan 6 algoritma Machine Learning beserta dataset praktikum dan tugas UAS menggunakan parameter performa terbaik.

Aplikasi punya dua modul utama untuk tugas UAS:

- **Clustering (DBSCAN, Wholesale Customers).** Data diproses sekaligus (batch). Halaman menampilkan label cluster, jumlah noise, visualisasi PCA, dan ringkasan karakteristik tiap cluster.
- **Classification (AdaBoost, Banknote Authentication).** Halaman menampilkan hasil prediksi, peluang tiap kelas, dan ringkasan evaluasi model.

## Ringkasan Model, Nilai K, Train-Test Split & Performa Terbaik

| Algoritma | Dataset | Nilai K | Train-Test Split | Performa Terbaik |
| :--- | :--- | :--- | :--- | :--- |
| **K-Nearest Neighbors (KNN)** | `balance_scale.csv` | `K = 13` (Optimal K=1..20) | `80% Train : 20% Test` (500 : 125) | Akurasi **93.60%** |
| **K-Nearest Neighbors (KNN)** | `Iris.csv` | `K = 5` (Optimal K=1..20) | `80% Train : 20% Test` (120 : 30) | Akurasi **100.00%** (Terbaik Iris) |
| **Gaussian Naive Bayes** | `balance_scale.csv` | Tidak ada (Non-K) | `80% Train : 20% Test` (500 : 125) | Akurasi **93.60%** |
| **Gaussian Naive Bayes** | `Iris.csv` | Tidak ada (Non-K) | `70% Train : 30% Test` (105 : 45) | Akurasi **100.00%** (Terbaik Iris) |
| **Categorical Naive Bayes** | `balance_scale.csv` | Tidak ada (Non-K) | `80% Train : 20% Test` (500 : 125) | Akurasi **95.20%** (Terbaik Balance) |
| **Categorical Naive Bayes** | `Iris.csv` (6 Bins) | Tidak ada (Non-K) | `70% Train : 30% Test` (105 : 45) | Akurasi **97.78%** |
| **AdaBoost** | `data_banknote_authentication.csv` | `n_estimators = 100` | `80% Train : 20% Test` (1.078 : 270), `random_state = 42` | Akurasi **99.63%** (1 salah dari 270 data uji) |
| **DBSCAN** | `wholesale_customers.csv` | `eps = 0.7`, `min_samples = 7` | Tidak ada, seluruh data diproses sekaligus (440 data) | 2 cluster, 104 noise, Silhouette **0.4332** |
| **Linear Regression** | `DatasetHargaRumah.xlsx` | Tidak ada (Non-K) | `80% Train : 20% Test` (1.200 : 300) | R² = **0.9360** (MAE 71.82 Juta) |
| **Linear Regression** | `Concrete_Data.xls` | Tidak ada (Non-K) | `80% Train : 20% Test` (804 : 201) | R² = **0.5801** (MAE 8.90 MPa) |

## Catatan DBSCAN

DBSCAN tidak punya fungsi `predict`, jadi satu data baru tidak bisa langsung ditebak clusternya. Karena itu modul Clustering bekerja secara batch: seluruh data distandarkan lalu dikelompokkan ulang setiap kali `eps` atau `min_samples` diubah. Pengguna juga bisa mengunggah file CSV lain, asalkan punya enam kolom belanja (`Fresh`, `Milk`, `Grocery`, `Frozen`, `Detergents_Paper`, `Delicassen`). Kolom `Channel` dan `Region` tidak dipakai membentuk cluster, hanya ditampilkan sebagai bahan tafsir.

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
  classification.py     Prediksi KNN, Gaussian NB, Categorical NB, AdaBoost
  clustering.py         Halaman DBSCAN (batch, visualisasi, ringkasan cluster)
  regression.py         Prediksi Linear Regression
  visualization.py      Grafik interaktif Plotly
  reference.py          Dataset, gambar evaluasi, dan ringkasan performa model
models/                 Model hasil training (.joblib)
datasets/               Dataset
images/                 Gambar evaluasi training
notebooks/              Notebook pelatihan model
```
