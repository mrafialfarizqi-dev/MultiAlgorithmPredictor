# Prediksi untuk model klasifikasi (KNN, Gaussian NB, Categorical NB).

import numpy as np
import streamlit as st

from src.config import BALANCE_LABEL_MAP
from src.prediction.common import render_result_banner


def render_probability_bars(model, x_input, label_map: dict | None = None) -> float:
    if not hasattr(model, "predict_proba"):
        return 0.0
    proba = model.predict_proba(x_input)[0]
    classes = [label_map.get(c, str(c)) if label_map else str(c) for c in model.classes_]
    pairs = sorted(zip(classes, proba), key=lambda x: x[1], reverse=True)

    st.markdown("**Class Probability Distribution**")
    for label, p in pairs:
        c_lbl, c_pct = st.columns([4, 1])
        c_lbl.caption(label)
        c_pct.caption(f"**{p*100:.1f}%**")
        st.progress(float(np.clip(p, 0.0, 1.0)))
    return float(pairs[0][1] * 100)


def render_classification(cfg: dict, data_model: dict, fitur: list):
    group = cfg["group"]

    # input diproses sama seperti saat training
    if "scaler" in data_model:
        x_in = data_model["scaler"].transform([fitur])
    elif "discretizer" in data_model:
        x_in = data_model["discretizer"].transform([fitur]).astype(int)
    else:
        x_in = [fitur]

    hasil = data_model["model"].predict(x_in)[0]
    hasil_label = BALANCE_LABEL_MAP.get(hasil, hasil) if group == "balance" else str(hasil)

    render_result_banner(
        "Predicted Class",
        hasil_label,
        f"Live Inference | {data_model['n_train']} train / {data_model['n_test']} test",
    )
    conf = render_probability_bars(data_model["model"], x_in, BALANCE_LABEL_MAP if group == "balance" else None)
    return f"Confidence: {conf:.1f}%", None
