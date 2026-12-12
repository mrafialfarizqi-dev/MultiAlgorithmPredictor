# Menampilkan judul halaman dan metrik performa model.

import streamlit as st


def render_header(cfg: dict, data_model: dict):
    algoritma, dataset = cfg["algoritma"], cfg["dataset"]
    tipe_model, group = cfg["tipe_model"], cfg["group"]

    judul_tampil = f"{algoritma.split('. ', 1)[1]} - {dataset}" if dataset else "K-Means Clustering - Iris Cluster"

    h_left, h_right = st.columns([6, 4])
    with h_left:
        st.markdown(f"## {judul_tampil}")
        st.caption(cfg["deskripsi"])

    with h_right:
        # metrik yang tampil berbeda untuk tiap jenis model
        if tipe_model == "Classification":
            acc = data_model.get("akurasi_terbaik", data_model.get("akurasi", 0)) * 100
            k_txt = f"K = {data_model['k_terbaik']}" if "k_terbaik" in data_model else ("6 Bins" if "discretizer" in data_model else "Non-K")
            split_txt = f"{data_model['train_ratio']}% : {data_model['test_ratio']}%"
            pills = [f"Akurasi: {acc:.2f}%", k_txt, f"Split: {split_txt}"]
        elif tipe_model == "Regression":
            satuan = "Juta" if group == "rumah" else "MPa"
            pills = [f"R²: {data_model['r2']:.4f}", f"MAE: {data_model['mae']:.2f} {satuan}", f"Split: {data_model['train_ratio']}% : {data_model['test_ratio']}%"]
        else:
            pills = [f"Silhouette: {data_model['silhouette_score']:.4f}", f"K = {data_model['n_clusters']} Cluster", f"Data: {data_model['n_total']} (100%)"]

        st.markdown(
            "<div style='text-align:right;padding-top:10px;'>" + "".join(f"<span class='metric-pill'>{p}</span>" for p in pills) + "</div>",
            unsafe_allow_html=True,
        )
