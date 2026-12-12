# Menampilkan sidebar untuk memilih algoritma dan dataset.

import streamlit as st

from src.config import ALGORITMA_LIST, DATASET_OPTIONS, get_active_config


def render_sidebar() -> dict:
    st.sidebar.markdown("### ML Model Studio")
    st.sidebar.caption("Multi-Algorithm Predictor | Kelompok 8 (3B)")
    st.sidebar.divider()

    algoritma = st.sidebar.radio("SELECT ALGORITHM", ALGORITMA_LIST)

    # dataset hanya dipilih kalau algoritmanya punya lebih dari satu dataset
    dataset_pilihan = None
    if algoritma in DATASET_OPTIONS:
        dataset_pilihan = st.sidebar.selectbox("Pilih Dataset:", DATASET_OPTIONS[algoritma])

    cfg = get_active_config(algoritma, dataset_pilihan)

    st.sidebar.markdown(
        f"""
    <div class="status-card">
        <div style="margin-bottom:8px;">
            <span class="badge-type">{cfg['tipe_model']}</span>
            <span class="badge-ready">Ready</span>
        </div>
        <div style="font-size:12px;color:#475569;line-height:1.45;">{cfg['deskripsi']}</div>
    </div>
    """,
        unsafe_allow_html=True,
    )
    return cfg
