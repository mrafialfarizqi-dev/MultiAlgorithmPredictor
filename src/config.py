# Berisi pengaturan aplikasi: nilai default, daftar algoritma, dan file model yang dipakai.

from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent.parent

# nilai awal form input
DEFAULTS = {
    "balance": {"lw": 4, "ld": 3, "rw": 2, "rd": 1},
    "iris": {"sl": 5.1, "sw": 3.5, "pl": 1.4, "pw": 0.2},
    "rumah": {"luas": 120, "kamar": 3, "mandi": 2, "usia": 5, "jarak": 7.5},
    "concrete": {"cem": 300.0, "slag": 100.0, "fly": 50.0, "wat": 180.0, "sup": 8.0, "coa": 1000.0, "fin": 700.0, "age": 28},
}

# contoh data untuk tombol Fill Sample Data
SAMPLES = {
    "balance": {"lw": 2, "ld": 2, "rw": 5, "rd": 4},
    "iris": {"sl": 6.3, "sw": 2.9, "pl": 5.6, "pw": 1.8},
    "rumah": {"luas": 180, "kamar": 4, "mandi": 3, "usia": 2, "jarak": 4.0},
    "concrete": {"cem": 425.0, "slag": 106.3, "fly": 0.0, "wat": 153.5, "sup": 16.5, "coa": 852.1, "fin": 887.1, "age": 28},
}

BALANCE_LABEL_MAP = {
    "L": "L - Left (Condong Kiri)",
    "R": "R - Right (Condong Kanan)",
    "B": "B - Balance (Seimbang)",
}

PALETTE = ["#4F46E5", "#10B981", "#D97706", "#0284C7", "#E11D48"]

ALGO_KNN = "1. K-Nearest Neighbors (KNN)"
ALGO_GNB = "2. Gaussian Naive Bayes"
ALGO_CNB = "3. Categorical Naive Bayes"
ALGO_LINREG = "4. Linear Regression"
ALGO_KMEANS = "5. K-Means Clustering"

ALGORITMA_LIST = [ALGO_KNN, ALGO_GNB, ALGO_CNB, ALGO_LINREG, ALGO_KMEANS]

DS_BALANCE = "Balance Scale"
DS_IRIS = "Iris"
DS_RUMAH = "Harga Rumah"
DS_CONCRETE = "Concrete Data (Kuat Tekan Beton)"

DATASET_OPTIONS = {
    ALGO_KNN: [DS_BALANCE, DS_IRIS],
    ALGO_GNB: [DS_BALANCE, DS_IRIS],
    ALGO_CNB: [DS_BALANCE, DS_IRIS],
    ALGO_LINREG: [DS_RUMAH, DS_CONCRETE],
}

ALGORITMA_INFO = {
    ALGO_KNN: {
        "tipe_model": "Classification",
        "deskripsi": "Instance-based classifier menggunakan jarak Euclidean pada K tetangga terdekat.",
    },
    ALGO_GNB: {
        "tipe_model": "Classification",
        "deskripsi": "Probabilistic classifier berbasis Teorema Bayes dengan asumsi distribusi Gaussian.",
    },
    ALGO_CNB: {
        "tipe_model": "Classification",
        "deskripsi": "Probabilistic classifier untuk fitur kategorikal maupun numerik terdiskritisasi.",
    },
    ALGO_LINREG: {
        "tipe_model": "Regression",
        "deskripsi": "Model regresi linear berganda untuk memprediksi nilai numerik kontinu.",
    },
    ALGO_KMEANS: {
        "tipe_model": "Clustering",
        "deskripsi": "Unsupervised clustering K-Means dengan K=3 optimal berdasarkan Elbow & Silhouette.",
    },
}

# file model, dataset, dan gambar untuk tiap kombinasi algoritma dan dataset
MODEL_REGISTRY = {
    (ALGO_KNN, DS_BALANCE): {
        "group": "balance",
        "model_path": "models/knn_balance.pkl",
        "ds_path": "datasets/balance_scale.csv",
        "imgs": [("images/k_knn_balance.png", "Pencarian K Optimal (K=13)"), ("images/cm_knn_balance.png", "Confusion Matrix KNN")],
    },
    (ALGO_KNN, DS_IRIS): {
        "group": "iris",
        "model_path": "models/knn_iris.pkl",
        "ds_path": "datasets/Iris.csv",
        "imgs": [("images/k_knn_iris.png", "Pencarian K Optimal (K=5)"), ("images/cm_knn_iris.png", "Confusion Matrix KNN")],
    },
    (ALGO_GNB, DS_BALANCE): {
        "group": "balance",
        "model_path": "models/gnb_balance.pkl",
        "ds_path": "datasets/balance_scale.csv",
        "imgs": [("images/cm_gnb_balance.png", "Confusion Matrix Gaussian NB")],
    },
    (ALGO_GNB, DS_IRIS): {
        "group": "iris",
        "model_path": "models/gnb_iris.pkl",
        "ds_path": "datasets/Iris.csv",
        "imgs": [("images/cm_gnb_iris.png", "Confusion Matrix Gaussian NB")],
    },
    (ALGO_CNB, DS_BALANCE): {
        "group": "balance",
        "model_path": "models/cnb_balance.pkl",
        "ds_path": "datasets/balance_scale.csv",
        "imgs": [("images/cm_cnb_balance.png", "Confusion Matrix Categorical NB")],
    },
    (ALGO_CNB, DS_IRIS): {
        "group": "iris",
        "model_path": "models/cnb_iris.pkl",
        "ds_path": "datasets/Iris.csv",
        "imgs": [("images/cm_cnb_iris.png", "Confusion Matrix Categorical NB")],
    },
    (ALGO_LINREG, DS_RUMAH): {
        "group": "rumah",
        "model_path": "models/linreg_rumah.pkl",
        "ds_path": "datasets/DatasetHargaRumah.xlsx",
        "imgs": [("images/reg_rumah.png", "Actual vs Predicted - Harga Rumah")],
    },
    (ALGO_LINREG, DS_CONCRETE): {
        "group": "concrete",
        "model_path": "models/linreg_concrete.pkl",
        "ds_path": "datasets/Concrete_Data.xls",
        "imgs": [("images/reg_concrete.png", "Actual vs Predicted - Kuat Tekan Beton")],
    },
    # k-means tidak punya pilihan dataset, jadi kuncinya None
    (ALGO_KMEANS, None): {
        "group": "iris",
        "model_path": "models/kmeans_iris.pkl",
        "ds_path": "datasets/IrisCluster.xlsx",
        "imgs": [
            ("images/elbow_kmeans.png", "Elbow Method (K=3)"),
            ("images/silhouette_kmeans.png", "Silhouette Analysis (K=2..10)"),
            ("images/scatter_kmeans.png", "Visualisasi Clustering K-Means"),
        ],
    },
}


def get_active_config(algoritma: str, dataset: str | None) -> dict:
    cfg = {"algoritma": algoritma, "dataset": dataset}
    cfg.update(ALGORITMA_INFO[algoritma])
    cfg.update(MODEL_REGISTRY[(algoritma, dataset)])
    return cfg


# isi tabel ringkasan, ditulis manual dari hasil training
RINGKASAN_MODEL = [
    {"Algoritma": "KNN", "Dataset": "Balance Scale", "Parameter": "K = 13", "Split": "80% : 20%", "Performa": "Akurasi 93.60%"},
    {"Algoritma": "KNN", "Dataset": "Iris", "Parameter": "K = 5", "Split": "80% : 20%", "Performa": "Akurasi 100.00%"},
    {"Algoritma": "Gaussian NB", "Dataset": "Balance Scale", "Parameter": "Non-K", "Split": "80% : 20%", "Performa": "Akurasi 93.60%"},
    {"Algoritma": "Gaussian NB", "Dataset": "Iris", "Parameter": "Non-K", "Split": "70% : 30%", "Performa": "Akurasi 100.00%"},
    {"Algoritma": "Categorical NB", "Dataset": "Balance Scale", "Parameter": "Non-K", "Split": "80% : 20%", "Performa": "Akurasi 95.20%"},
    {"Algoritma": "Categorical NB", "Dataset": "Iris", "Parameter": "6 Bins", "Split": "70% : 30%", "Performa": "Akurasi 97.78%"},
    {"Algoritma": "Linear Regression", "Dataset": "Harga Rumah", "Parameter": "Non-K", "Split": "80% : 20%", "Performa": "R² 0.9360 (MAE 71.82 Juta)"},
    {"Algoritma": "Linear Regression", "Dataset": "Concrete Data", "Parameter": "Non-K", "Split": "80% : 20%", "Performa": "R² 0.5801 (MAE 8.90 MPa)"},
    {"Algoritma": "K-Means", "Dataset": "Iris Cluster", "Parameter": "K = 3", "Split": "100% Data", "Performa": "Silhouette 0.5043"},
]
