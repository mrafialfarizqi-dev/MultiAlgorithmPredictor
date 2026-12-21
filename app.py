# Halaman utama aplikasi, mengatur urutan tampilan dan memanggil fungsi dari folder src.

import streamlit as st

from src.classification import render_classification
from src.clustering import render_clustering
from src.header import render_header
from src.inputs import render_inputs
from src.loaders import load_dataset, load_model
from src.reference import render_dataset_reference, render_model_summary
from src.regression import render_regression
from src.sidebar import render_sidebar
from src.visualization import render_visualization

st.set_page_config(page_title="ML Model Studio - Kelompok 8", layout="wide")

cfg = render_sidebar()

# ambil model dan dataset sesuai pilihan user
data_model = load_model(cfg["model_path"])
df = load_dataset(cfg["ds_path"])

render_header(cfg, data_model)

if cfg["tipe_model"] == "Clustering":
    render_clustering(data_model, df)
else:
    fitur = render_inputs(cfg)

    col_out, col_viz = st.columns([5, 7])

    with col_out:
        with st.container(border=True):
            st.markdown("#### Prediction Output")
            if cfg["tipe_model"] == "Classification":
                render_classification(cfg, data_model, fitur)
                hasil_angka = None
            else:
                hasil_angka = render_regression(cfg, data_model, fitur)

    with col_viz:
        with st.container(border=True):
            st.markdown("#### Model Visualization")
            st.caption("Posisi input Anda ditandai pada grafik interaktif.")
            render_visualization(cfg, df, fitur, hasil_angka)

render_dataset_reference(cfg, df, data_model)
render_model_summary()
