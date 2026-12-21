# Menampilkan cuplikan dataset, gambar evaluasi training, dan tabel ringkasan semua model.

import pandas as pd
import streamlit as st

from src.config import BASE_DIR

# isi tabel ringkasan, ditulis manual dari hasil training
RINGKASAN_MODEL = [
    {"Algoritma": "KNN", "Dataset": "Balance Scale", "Parameter": "K = 13", "Split": "80% : 20%", "Performa": "Akurasi 93.60%"},
    {"Algoritma": "KNN", "Dataset": "Iris", "Parameter": "K = 5", "Split": "80% : 20%", "Performa": "Akurasi 100.00%"},
    {"Algoritma": "Gaussian NB", "Dataset": "Balance Scale", "Parameter": "Non-K", "Split": "80% : 20%", "Performa": "Akurasi 93.60%"},
    {"Algoritma": "Gaussian NB", "Dataset": "Iris", "Parameter": "Non-K", "Split": "70% : 30%", "Performa": "Akurasi 100.00%"},
    {"Algoritma": "Categorical NB", "Dataset": "Balance Scale", "Parameter": "Non-K", "Split": "80% : 20%", "Performa": "Akurasi 95.20%"},
    {"Algoritma": "Categorical NB", "Dataset": "Iris", "Parameter": "6 Bins", "Split": "70% : 30%", "Performa": "Akurasi 97.78%"},
    {"Algoritma": "AdaBoost", "Dataset": "Banknote Authentication", "Parameter": "100 Estimator", "Split": "80% : 20%", "Performa": "Akurasi 99.63%"},
    {"Algoritma": "DBSCAN", "Dataset": "Wholesale Customers", "Parameter": "eps 0.7, min_samples 7", "Split": "Seluruh data (batch)", "Performa": "2 cluster, 104 noise, Silhouette 0.4332"},
    {"Algoritma": "Linear Regression", "Dataset": "Harga Rumah", "Parameter": "Non-K", "Split": "80% : 20%", "Performa": "R² 0.9360 (MAE 71.82 Juta)"},
    {"Algoritma": "Linear Regression", "Dataset": "Concrete Data", "Parameter": "Non-K", "Split": "80% : 20%", "Performa": "R² 0.5801 (MAE 8.90 MPa)"},
]


def render_dataset_reference(cfg: dict, df: pd.DataFrame, data_model: dict):
    kode_algo, kode_dataset = cfg["kode_algo"], cfg["kode_dataset"]

    # daftar gambar: (lokasi file, keterangan)
    if cfg["tipe_model"] == "Regression":
        gambar = [(f"images/reg_{kode_dataset}.png", f"Actual vs Predicted - {cfg['dataset']}")]
    elif cfg["tipe_model"] == "Clustering":
        gambar = [
            ("images/kdist_dbscan_wholesale.png", "K-Distance Plot (dasar memilih eps)"),
            ("images/pca_dbscan_wholesale.png", "Hasil Cluster DBSCAN (PCA 2D)"),
        ]
    else:
        gambar = []
        if kode_algo == "knn":
            gambar.append((f"images/k_knn_{kode_dataset}.png", f"Pencarian K Optimal (K={data_model['k_terbaik']})"))
        gambar.append((f"images/cm_{kode_algo}_{kode_dataset}.png", f"Confusion Matrix {cfg['algoritma']}"))
        if kode_algo == "adaboost":
            gambar.append((f"images/imp_{kode_algo}_{kode_dataset}.png", "Kepentingan Fitur"))

    with st.expander("Dataset & Feature Reference"):
        st.caption(f"Total baris: {df.shape[0]} | Total kolom: {df.shape[1]}")
        st.dataframe(df.head(10), use_container_width=True)

        st.markdown("**Grafik Evaluasi Training**")
        kolom = st.columns(2)
        for k, (path, keterangan) in zip(kolom, gambar):
            k.image(str(BASE_DIR / path), caption=keterangan, use_container_width=True)

        if "report" in data_model:
            st.markdown("**Classification Report (data uji)**")
            st.dataframe(data_model["report"], use_container_width=True)


def render_model_summary():
    with st.expander("Ringkasan Performa Seluruh Model (10 Model)"):
        st.dataframe(pd.DataFrame(RINGKASAN_MODEL), use_container_width=True, hide_index=True)
