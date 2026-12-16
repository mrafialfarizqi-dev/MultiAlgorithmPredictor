# Menampilkan sidebar untuk memilih algoritma dan dataset.

import streamlit as st

from src.config import ALGORITMA, get_config


def render_sidebar() -> dict:
    st.sidebar.markdown("### ML Model Studio")
    st.sidebar.caption("Multi-Algorithm Predictor | Kelompok 8 (3B)")

    algoritma = st.sidebar.radio("Pilih Algoritma:", list(ALGORITMA))
    dataset = st.sidebar.selectbox("Pilih Dataset:", ALGORITMA[algoritma]["dataset"])

    cfg = get_config(algoritma, dataset)
    st.sidebar.info(f"{cfg['tipe_model']}: {cfg['deskripsi']}")
    return cfg
