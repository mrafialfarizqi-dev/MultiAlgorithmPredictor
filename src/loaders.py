# Berisi fungsi untuk membaca model .joblib dan dataset.

import joblib
import pandas as pd
import streamlit as st

from src.config import BASE_DIR


# cache supaya model tidak dibaca ulang setiap kali input berubah
@st.cache_resource
def load_model(path: str):
    return joblib.load(BASE_DIR / path)


@st.cache_data
def load_dataset(path: str) -> pd.DataFrame:
    file_path = BASE_DIR / path
    if file_path.suffix == ".csv":
        return pd.read_csv(file_path)
    return pd.read_excel(file_path)
