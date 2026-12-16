# Prediksi untuk model regresi linear.

import pandas as pd
import streamlit as st


def render_regression(cfg: dict, data_model: dict, fitur: list) -> float:
    # model dilatih dengan nama kolom, jadi input dibuat dalam bentuk dataframe
    input_df = pd.DataFrame([fitur], columns=data_model["features"])
    hasil = float(data_model["model"].predict(input_df).ravel()[0])

    if cfg["kode_dataset"] == "rumah":
        teks = f"Rp {hasil:,.2f} Juta"
    else:
        teks = f"{hasil:.2f} MPa"

    st.metric("Estimated Value", teks)
    st.caption(f"R² = {data_model['r2']:.4f} | RMSE = {data_model['rmse']:.2f}")

    # hasil bisa negatif kalau input jauh dari data latih
    if hasil < 0:
        st.warning("Nilai negatif muncul karena kombinasi input berada di luar rentang data latih.")
    return hasil
