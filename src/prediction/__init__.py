# Memilih cara prediksi sesuai jenis model lalu menampilkan hasilnya.

import streamlit as st

from src.prediction.classification import render_classification
from src.prediction.clustering import render_clustering
from src.prediction.common import render_engine_footer
from src.prediction.regression import render_regression

# pilih fungsi sesuai jenis model
RENDERERS = {
    "Classification": render_classification,
    "Regression": render_regression,
    "Clustering": render_clustering,
}


def render_prediction_card(cfg: dict, data_model: dict, fitur: list):
    with st.container(border=True):
        st.markdown("#### Prediction Output")
        meta_txt, pred_numeric = RENDERERS[cfg["tipe_model"]](cfg, data_model, fitur)
        render_engine_footer(meta_txt)
    return pred_numeric
