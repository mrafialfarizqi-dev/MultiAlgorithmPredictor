# Halaman utama aplikasi, hanya mengatur urutan tampilan dan memanggil fungsi dari folder src.

import streamlit as st

from src.header import render_header
from src.inputs import render_input_card
from src.loaders import load_css, load_dataset, load_model
from src.prediction import render_prediction_card
from src.reference import render_dataset_reference, render_model_summary
from src.sidebar import render_sidebar
from src.visualization import render_visualization_card

st.set_page_config(
    page_title="ML Model Studio - Kelompok 8",
    layout="wide",
)

load_css("assets/style.css")

cfg = render_sidebar()

# ambil model dan dataset sesuai pilihan user
data_model = load_model(cfg["model_path"])
df = load_dataset(cfg["ds_path"])

render_header(cfg, data_model)

fitur = render_input_card(cfg)

col_out, col_viz = st.columns([5, 7])
with col_out:
    # nilai ini hanya terisi kalau modelnya regresi
    pred_numeric = render_prediction_card(cfg, data_model, fitur)
with col_viz:
    render_visualization_card(cfg, df, fitur, data_model, pred_numeric)

render_dataset_reference(cfg, df, data_model)
render_model_summary()
