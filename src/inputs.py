# Menampilkan form input fitur beserta tombol contoh data dan reset.

import streamlit as st

from src.config import ALGO_CNB, DEFAULTS, SAMPLES


# isi input dengan nilai preset lewat session_state
def apply_preset(group: str, values: dict):
    for k, v in values.items():
        st.session_state[f"{group}_{k}"] = v


def init_group_state(group: str):
    for k, v in DEFAULTS[group].items():
        st.session_state.setdefault(f"{group}_{k}", v)


def render_inputs(group: str, use_selectbox: bool = False) -> list:
    init_group_state(group)
    col1, col2 = st.columns(2)

    if group == "balance":
        # categorical nb memakai dropdown karena fiturnya kategori
        if use_selectbox:
            with col1:
                lw = st.selectbox("L-Weight (1 - 5)", [1, 2, 3, 4, 5], key="balance_lw")
                ld = st.selectbox("L-Distance (1 - 5)", [1, 2, 3, 4, 5], key="balance_ld")
            with col2:
                rw = st.selectbox("R-Weight (1 - 5)", [1, 2, 3, 4, 5], key="balance_rw")
                rd = st.selectbox("R-Distance (1 - 5)", [1, 2, 3, 4, 5], key="balance_rd")
        else:
            with col1:
                lw = st.number_input("L-Weight (1 - 5)", 1, 5, key="balance_lw")
                ld = st.number_input("L-Distance (1 - 5)", 1, 5, key="balance_ld")
            with col2:
                rw = st.number_input("R-Weight (1 - 5)", 1, 5, key="balance_rw")
                rd = st.number_input("R-Distance (1 - 5)", 1, 5, key="balance_rd")
        return [lw, ld, rw, rd]

    if group == "iris":
        with col1:
            sl = st.number_input("Sepal Length (cm)", 0.0, 10.0, step=0.1, key="iris_sl")
            sw = st.number_input("Sepal Width (cm)", 0.0, 10.0, step=0.1, key="iris_sw")
        with col2:
            pl = st.number_input("Petal Length (cm)", 0.0, 10.0, step=0.1, key="iris_pl")
            pw = st.number_input("Petal Width (cm)", 0.0, 10.0, step=0.1, key="iris_pw")
        return [sl, sw, pl, pw]

    if group == "rumah":
        with col1:
            luas = st.number_input("Luas Bangunan (m²)", 20, 1000, key="rumah_luas")
            kamar = st.number_input("Jumlah Kamar Tidur", 1, 15, key="rumah_kamar")
            mandi = st.number_input("Jumlah Kamar Mandi", 1, 10, key="rumah_mandi")
        with col2:
            usia = st.number_input("Usia Rumah (tahun)", 0, 100, key="rumah_usia")
            jarak = st.number_input("Jarak ke Pusat Kota (km)", 0.0, 100.0, step=0.5, key="rumah_jarak")
        return [luas, kamar, mandi, usia, jarak]

    with col1:
        cem = st.number_input("Cement (kg/m³)", 0.0, 1000.0, key="concrete_cem")
        slag = st.number_input("Blast Furnace Slag (kg/m³)", 0.0, 1000.0, key="concrete_slag")
        fly = st.number_input("Fly Ash (kg/m³)", 0.0, 1000.0, key="concrete_fly")
        wat = st.number_input("Water (kg/m³)", 0.0, 500.0, key="concrete_wat")
    with col2:
        sup = st.number_input("Superplasticizer (kg/m³)", 0.0, 100.0, key="concrete_sup")
        coa = st.number_input("Coarse Aggregate (kg/m³)", 0.0, 1500.0, key="concrete_coa")
        fin = st.number_input("Fine Aggregate (kg/m³)", 0.0, 1500.0, key="concrete_fin")
        age = st.number_input("Age / Umur Beton (hari)", 1, 365, key="concrete_age")
    return [cem, slag, fly, wat, sup, coa, fin, age]


def render_input_card(cfg: dict) -> list:
    group = cfg["group"]
    with st.container(border=True):
        in_head, in_btn1, in_btn2 = st.columns([5, 2.5, 2.5])
        with in_head:
            st.markdown("#### Input Feature Parameters")
            st.caption("Masukkan nilai fitur secara manual atau gunakan tombol contoh data.")
        with in_btn1:
            st.button("Fill Sample Data", use_container_width=True, on_click=apply_preset, args=(group, SAMPLES[group]))
        with in_btn2:
            st.button("Reset Inputs", use_container_width=True, on_click=apply_preset, args=(group, DEFAULTS[group]))

        fitur = render_inputs(group, use_selectbox=(cfg["algoritma"] == ALGO_CNB and group == "balance"))
        btn_label = "Assign Cluster" if cfg["tipe_model"] == "Clustering" else "Run Prediction"
        st.button(btn_label, type="primary")
    return fitur
