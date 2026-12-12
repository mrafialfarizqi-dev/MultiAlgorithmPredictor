# Menampilkan cuplikan dataset, gambar evaluasi, dan tabel ringkasan model.

import pandas as pd
import streamlit as st

from src.config import BASE_DIR, RINGKASAN_MODEL


def render_dataset_reference(cfg: dict, df: pd.DataFrame, data_model: dict):
    with st.expander("Dataset & Feature Reference"):
        st.caption(f"Total baris: **{df.shape[0]}** | Total kolom: **{df.shape[1]}**")
        st.dataframe(df.head(10), use_container_width=True)

        # tabel ini hanya ada untuk k-means
        if cfg["tipe_model"] == "Clustering":
            st.markdown("**Evaluasi Inertia vs. Silhouette Score (K = 1..10)**")
            st.dataframe(pd.DataFrame(data_model["eval_table"]), use_container_width=True, hide_index=True)

        st.markdown("**Grafik Evaluasi Training**")
        imgs = cfg["imgs"]
        img_cols = st.columns(min(len(imgs), 2))
        for i, (rel_img, caption) in enumerate(imgs):
            img_cols[i % len(img_cols)].image(str(BASE_DIR / rel_img), caption=caption, use_container_width=True)


def render_model_summary():
    with st.expander("Ringkasan Performa Seluruh Model (9 Model)"):
        st.dataframe(pd.DataFrame(RINGKASAN_MODEL), use_container_width=True, hide_index=True)
