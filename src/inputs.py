# Menampilkan form input fitur sesuai dataset yang dipilih dan mengembalikan nilainya.

import streamlit as st


def render_inputs(cfg: dict) -> list:
    kode = cfg["kode_dataset"]

    with st.container(border=True):
        st.markdown("#### Input Feature Parameters")
        col1, col2 = st.columns(2)

        if kode == "balance":
            # Categorical NB memakai dropdown karena fiturnya berupa kategori
            if cfg["kode_algo"] == "cnb":
                with col1:
                    lw = st.selectbox("L-Weight (1 - 5)", [1, 2, 3, 4, 5], index=3)
                    ld = st.selectbox("L-Distance (1 - 5)", [1, 2, 3, 4, 5], index=2)
                with col2:
                    rw = st.selectbox("R-Weight (1 - 5)", [1, 2, 3, 4, 5], index=1)
                    rd = st.selectbox("R-Distance (1 - 5)", [1, 2, 3, 4, 5], index=0)
            else:
                with col1:
                    lw = st.number_input("L-Weight (1 - 5)", 1, 5, 4)
                    ld = st.number_input("L-Distance (1 - 5)", 1, 5, 3)
                with col2:
                    rw = st.number_input("R-Weight (1 - 5)", 1, 5, 2)
                    rd = st.number_input("R-Distance (1 - 5)", 1, 5, 1)
            return [lw, ld, rw, rd]

        if kode == "iris":
            with col1:
                sl = st.number_input("Sepal Length (cm)", 0.0, 10.0, 5.1, step=0.1)
                sw = st.number_input("Sepal Width (cm)", 0.0, 10.0, 3.5, step=0.1)
            with col2:
                pl = st.number_input("Petal Length (cm)", 0.0, 10.0, 1.4, step=0.1)
                pw = st.number_input("Petal Width (cm)", 0.0, 10.0, 0.2, step=0.1)
            return [sl, sw, pl, pw]

        if kode == "banknote":
            with col1:
                var = st.number_input("Variance", -20.0, 20.0, 3.6216, step=0.1, format="%.4f")
                skew = st.number_input("Skewness", -20.0, 20.0, 8.6661, step=0.1, format="%.4f")
            with col2:
                curt = st.number_input("Curtosis", -20.0, 30.0, -2.8073, step=0.1, format="%.4f")
                ent = st.number_input("Entropy", -20.0, 20.0, -0.44699, step=0.1, format="%.4f")
            return [var, skew, curt, ent]

        if kode == "rumah":
            with col1:
                luas = st.number_input("Luas Bangunan (m²)", 20, 1000, 120)
                kamar = st.number_input("Jumlah Kamar Tidur", 1, 15, 3)
                mandi = st.number_input("Jumlah Kamar Mandi", 1, 10, 2)
            with col2:
                usia = st.number_input("Usia Rumah (tahun)", 0, 100, 5)
                jarak = st.number_input("Jarak ke Pusat Kota (km)", 0.0, 100.0, 7.5, step=0.5)
            return [luas, kamar, mandi, usia, jarak]

        # sisanya dataset concrete
        with col1:
            cem = st.number_input("Cement (kg/m³)", 0.0, 1000.0, 300.0)
            slag = st.number_input("Blast Furnace Slag (kg/m³)", 0.0, 1000.0, 100.0)
            fly = st.number_input("Fly Ash (kg/m³)", 0.0, 1000.0, 50.0)
            wat = st.number_input("Water (kg/m³)", 0.0, 500.0, 180.0)
        with col2:
            sup = st.number_input("Superplasticizer (kg/m³)", 0.0, 100.0, 8.0)
            coa = st.number_input("Coarse Aggregate (kg/m³)", 0.0, 1500.0, 1000.0)
            fin = st.number_input("Fine Aggregate (kg/m³)", 0.0, 1500.0, 700.0)
            age = st.number_input("Age / Umur Beton (hari)", 1, 365, 28)
        return [cem, slag, fly, wat, sup, coa, fin, age]
