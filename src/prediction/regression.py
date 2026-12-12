# Prediksi untuk model regresi linear.

import pandas as pd
import streamlit as st

from src.prediction.common import render_result_banner


def render_regression(cfg: dict, data_model: dict, fitur: list):
    group = cfg["group"]

    # model dilatih dengan nama kolom, jadi input dibuat dalam bentuk dataframe
    input_df = pd.DataFrame([fitur], columns=data_model["features"])
    pred_numeric = float(data_model["model"].predict(input_df).ravel()[0])
    hasil_str = f"Rp {pred_numeric:,.2f} Juta" if group == "rumah" else f"{pred_numeric:.2f} MPa"

    render_result_banner(
        "Estimated Value",
        hasil_str,
        f"R² = {data_model['r2']:.4f} | RMSE = {data_model['rmse']:.2f}",
    )
    # hasil bisa negatif kalau input jauh dari data latih
    if pred_numeric < 0:
        st.warning("Nilai negatif muncul karena kombinasi input berada di luar rentang data latih.")
    return f"Features: {len(data_model['features'])}", pred_numeric
