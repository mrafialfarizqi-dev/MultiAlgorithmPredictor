# Menampilkan judul halaman dan tiga angka performa model.

import streamlit as st


def render_header(cfg: dict, data_model: dict):
    st.header(f"{cfg['algoritma']} - {cfg['dataset']}")
    st.caption(cfg["deskripsi"])

    # halaman clustering menampilkan angkanya sendiri
    if cfg["tipe_model"] == "Clustering":
        return

    split = f"{data_model['train_ratio']}% : {data_model['test_ratio']}%"
    kolom1, kolom2, kolom3 = st.columns(3)

    if cfg["tipe_model"] == "Classification":
        akurasi = data_model.get("akurasi_terbaik", data_model["akurasi"]) * 100
        if "k_terbaik" in data_model:
            parameter = f"K = {data_model['k_terbaik']}"
        elif "discretizer" in data_model:
            parameter = f"{data_model['discretizer'].n_bins} Bins"
        elif hasattr(data_model["model"], "n_estimators"):
            parameter = f"{data_model['model'].n_estimators} Estimator"
        else:
            parameter = "Non-K"
        kolom1.metric("Akurasi", f"{akurasi:.2f}%")
        kolom2.metric("Parameter", parameter)
    else:
        satuan = "Juta" if cfg["kode_dataset"] == "rumah" else "MPa"
        kolom1.metric("R²", f"{data_model['r2']:.4f}")
        kolom2.metric("MAE", f"{data_model['mae']:.2f} {satuan}")

    kolom3.metric("Split Train : Test", split)
