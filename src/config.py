# Berisi daftar algoritma, daftar dataset, dan fungsi untuk menyusun pengaturan halaman.

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# kode dipakai untuk menyusun nama file model dan gambar
ALGORITMA = {
    "K-Nearest Neighbors (KNN)": {
        "kode": "knn",
        "tipe_model": "Classification",
        "deskripsi": "Klasifikasi berdasarkan jarak Euclidean ke K tetangga terdekat.",
        "dataset": ["Balance Scale", "Iris"],
    },
    "Gaussian Naive Bayes": {
        "kode": "gnb",
        "tipe_model": "Classification",
        "deskripsi": "Klasifikasi berbasis Teorema Bayes dengan asumsi distribusi Gaussian.",
        "dataset": ["Balance Scale", "Iris"],
    },
    "Categorical Naive Bayes": {
        "kode": "cnb",
        "tipe_model": "Classification",
        "deskripsi": "Klasifikasi berbasis Teorema Bayes untuk fitur berupa kategori.",
        "dataset": ["Balance Scale", "Iris"],
    },
    "Linear Regression": {
        "kode": "linreg",
        "tipe_model": "Regression",
        "deskripsi": "Regresi linear berganda untuk memprediksi nilai angka.",
        "dataset": ["Harga Rumah", "Concrete Data (Kuat Tekan Beton)"],
    },
    "AdaBoost": {
        "kode": "adaboost",
        "tipe_model": "Classification",
        "deskripsi": "Gabungan banyak pohon sederhana (stump) yang saling memperbaiki kesalahan.",
        "dataset": ["Banknote Authentication"],
    },
    "DBSCAN": {
        "kode": "dbscan",
        "tipe_model": "Clustering",
        "deskripsi": "Pengelompokan berdasarkan kepadatan data, titik yang terpencil menjadi noise.",
        "dataset": ["Wholesale Customers"],
    },
}

DATASET = {
    "Balance Scale": {"kode": "balance", "path": "datasets/balance_scale.csv"},
    "Iris": {"kode": "iris", "path": "datasets/Iris.csv"},
    "Harga Rumah": {"kode": "rumah", "path": "datasets/DatasetHargaRumah.xlsx"},
    "Concrete Data (Kuat Tekan Beton)": {"kode": "concrete", "path": "datasets/Concrete_Data.xls"},
    "Banknote Authentication": {"kode": "banknote", "path": "datasets/data_banknote_authentication.csv"},
    "Wholesale Customers": {"kode": "wholesale", "path": "datasets/wholesale_customers.csv"},
}

BALANCE_LABEL = {
    "L": "L - Left (Condong Kiri)",
    "R": "R - Right (Condong Kanan)",
    "B": "B - Balance (Seimbang)",
}

BANKNOTE_LABEL = {0: "0 - Asli (Genuine)", 1: "1 - Palsu (Forged)"}


def get_config(algoritma: str, dataset: str) -> dict:
    info = ALGORITMA[algoritma]
    kode_dataset = DATASET[dataset]["kode"]
    return {
        "algoritma": algoritma,
        "dataset": dataset,
        "tipe_model": info["tipe_model"],
        "deskripsi": info["deskripsi"],
        "kode_algo": info["kode"],
        "kode_dataset": kode_dataset,
        # contoh nama file: models/knn_iris.joblib
        "model_path": f"models/{info['kode']}_{kode_dataset}.joblib",
        "ds_path": DATASET[dataset]["path"],
    }
