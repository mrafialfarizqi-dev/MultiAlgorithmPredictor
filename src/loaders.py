# Berisi fungsi untuk membaca file CSS, model .pkl, dan dataset.

import joblib
import pandas as pd
import streamlit as st

from src.config import BASE_DIR


def load_css(relative_path: str):
    css = (BASE_DIR / relative_path).read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


# cache supaya model tidak dibaca ulang setiap kali input berubah
@st.cache_resource
def load_model(relative_path: str):
    return joblib.load(BASE_DIR / relative_path)


@st.cache_data
def load_dataset(relative_path: str) -> pd.DataFrame:
    file_path = BASE_DIR / relative_path
    if file_path.suffix.lower() == ".csv":
        return pd.read_csv(file_path)
    return pd.read_excel(file_path)
