# Prediksi untuk model klasifikasi (KNN, Gaussian NB, Categorical NB, AdaBoost).

import pandas as pd
import streamlit as st

from src.config import BALANCE_LABEL, BANKNOTE_LABEL


def render_classification(cfg: dict, data_model: dict, fitur: list):
    model = data_model["model"]

    # input diproses sama seperti saat training
    if "scaler" in data_model:
        x_input = data_model["scaler"].transform([fitur])
    elif "discretizer" in data_model:
        x_input = data_model["discretizer"].transform([fitur]).astype(int)
    elif "features" in data_model:
        # AdaBoost dilatih dari DataFrame, jadi input dibuat dengan nama kolom yang sama
        x_input = pd.DataFrame([fitur], columns=data_model["features"])
    else:
        x_input = [fitur]

    hasil = model.predict(x_input)[0]
    label = {"balance": BALANCE_LABEL, "banknote": BANKNOTE_LABEL}.get(cfg["kode_dataset"], {})

    st.metric("Predicted Class", label.get(hasil, str(hasil)))

    # peluang tiap kelas, diurutkan dari yang terbesar
    peluang = model.predict_proba(x_input)[0]
    urutan = sorted(zip(model.classes_, peluang), key=lambda x: x[1], reverse=True)

    st.markdown("**Class Probability Distribution**")
    for kelas, p in urutan:
        st.caption(f"{label.get(kelas, str(kelas))}: {p * 100:.1f}%")
        st.progress(float(p))

    st.caption(
        f"Confidence: {urutan[0][1] * 100:.1f}% | "
        f"{data_model['n_train']} train / {data_model['n_test']} test"
    )
