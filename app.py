from pathlib import Path
import joblib
import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

# Folder utama proyek. Dipakai agar path file (model, dataset, gambar) selalu benar
# di mana pun aplikasi dijalankan, termasuk saat sudah di-deploy.
BASE_DIR = Path(__file__).resolve().parent

# Pengaturan halaman. Fungsi ini harus dipanggil paling awal sebelum perintah Streamlit lain.
# layout="wide" membuat konten memakai seluruh lebar layar.
st.set_page_config(
    page_title="ML Model Studio - Kelompok 8",
    layout="wide",
)


# -------------------------------------------------------------------------
# FUNGSI BANTU: MEMUAT CSS, MODEL, DAN DATASET
# -------------------------------------------------------------------------
def load_css(relative_path: str):
    """Membaca file CSS eksternal lalu menyisipkannya ke halaman.

    CSS dipisah ke file sendiri supaya app.py lebih singkat dan mudah dibaca.
    """
    css = (BASE_DIR / relative_path).read_text(encoding="utf-8")
    st.markdown(f"<style>{css}</style>", unsafe_allow_html=True)


# cache_resource menyimpan objek berat (seperti model) di memori sehingga
# file .pkl tidak dibaca ulang setiap kali pengguna mengubah input.
@st.cache_resource
def load_model(relative_path: str):
    """Membuka file model .pkl dengan joblib dan menyimpannya di cache."""
    return joblib.load(BASE_DIR / relative_path)


# cache_data menyimpan hasil berupa data (DataFrame) agar dataset
# tidak dibaca ulang dari disk pada setiap interaksi.
@st.cache_data
def load_dataset(relative_path: str) -> pd.DataFrame:
    """Membaca dataset berformat CSV atau Excel menjadi DataFrame pandas."""
    file_path = BASE_DIR / relative_path
    # Pilih cara membaca berdasarkan ekstensi file.
    if file_path.suffix.lower() == ".csv":
        return pd.read_csv(file_path)
    return pd.read_excel(file_path)


# Terapkan tema tampilan dari file CSS.
load_css("assets/style.css")

# -------------------------------------------------------------------------
# KONFIGURASI NILAI DEFAULT DAN CONTOH DATA (TOMBOL FILL SAMPLE / RESET)
# -------------------------------------------------------------------------
# DEFAULTS adalah nilai awal form input, dipakai saat halaman pertama dibuka
# dan saat tombol Reset Inputs ditekan.
DEFAULTS = {
    "balance": {"lw": 4, "ld": 3, "rw": 2, "rd": 1},
    "iris": {"sl": 5.1, "sw": 3.5, "pl": 1.4, "pw": 0.2},
    "rumah": {"luas": 120, "kamar": 3, "mandi": 2, "usia": 5, "jarak": 7.5},
    "concrete": {"cem": 300.0, "slag": 100.0, "fly": 50.0, "wat": 180.0, "sup": 8.0, "coa": 1000.0, "fin": 700.0, "age": 28},
}

# SAMPLES adalah contoh data yang akan terisi saat tombol Fill Sample Data ditekan.
SAMPLES = {
    "balance": {"lw": 2, "ld": 2, "rw": 5, "rd": 4},
    "iris": {"sl": 6.3, "sw": 2.9, "pl": 5.6, "pw": 1.8},
    "rumah": {"luas": 180, "kamar": 4, "mandi": 3, "usia": 2, "jarak": 4.0},
    "concrete": {"cem": 425.0, "slag": 106.3, "fly": 0.0, "wat": 153.5, "sup": 16.5, "coa": 852.1, "fin": 887.1, "age": 28},
}


def apply_preset(group: str, values: dict):
    """Mengisi kolom input dengan nilai preset (sample atau default).

    Nilai disimpan di st.session_state. Setiap input memakai key berformat
    "<grup>_<fitur>", sehingga mengubah session_state otomatis mengubah isi input.
    """
    for k, v in values.items():
        st.session_state[f"{group}_{k}"] = v


def init_group_state(group: str):
    """Mengisi nilai awal session_state untuk satu grup fitur.

    setdefault hanya mengisi jika key belum ada, jadi nilai yang sudah
    diubah pengguna tidak tertimpa saat halaman dimuat ulang.
    """
    for k, v in DEFAULTS[group].items():
        st.session_state.setdefault(f"{group}_{k}", v)


# Pemetaan label singkat kelas Balance Scale ke teks yang mudah dipahami pengguna.
BALANCE_LABEL_MAP = {
    "L": "L - Left (Condong Kiri)",
    "R": "R - Right (Condong Kanan)",
    "B": "B - Balance (Seimbang)",
}

# Warna yang dipakai pada grafik Plotly agar tampilannya konsisten.
PALETTE = ["#4F46E5", "#10B981", "#D97706", "#0284C7", "#E11D48"]


# -------------------------------------------------------------------------
# FUNGSI INPUT FITUR DAN VISUALISASI INTERAKTIF
# -------------------------------------------------------------------------
def render_inputs(group: str, use_selectbox: bool = False) -> list:
    """Menampilkan form input fitur dalam 2 kolom sesuai dataset yang dipilih.

    Mengembalikan list nilai fitur dengan urutan yang sama seperti saat model dilatih.
    """
    init_group_state(group)
    col1, col2 = st.columns(2)

    # Dataset Balance Scale: 4 fitur bernilai bulat 1 sampai 5.
    # Categorical NB memakai dropdown (selectbox) karena fiturnya bersifat kategori.
    if group == "balance":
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

    # Dataset Iris: 4 ukuran bunga dalam satuan cm.
    if group == "iris":
        with col1:
            sl = st.number_input("Sepal Length (cm)", 0.0, 10.0, step=0.1, key="iris_sl")
            sw = st.number_input("Sepal Width (cm)", 0.0, 10.0, step=0.1, key="iris_sw")
        with col2:
            pl = st.number_input("Petal Length (cm)", 0.0, 10.0, step=0.1, key="iris_pl")
            pw = st.number_input("Petal Width (cm)", 0.0, 10.0, step=0.1, key="iris_pw")
        return [sl, sw, pl, pw]

    # Dataset Harga Rumah: 5 fitur numerik.
    if group == "rumah":
        with col1:
            luas = st.number_input("Luas Bangunan (m²)", 20, 1000, key="rumah_luas")
            kamar = st.number_input("Jumlah Kamar Tidur", 1, 15, key="rumah_kamar")
            mandi = st.number_input("Jumlah Kamar Mandi", 1, 10, key="rumah_mandi")
        with col2:
            usia = st.number_input("Usia Rumah (tahun)", 0, 100, key="rumah_usia")
            jarak = st.number_input("Jarak ke Pusat Kota (km)", 0.0, 100.0, step=0.5, key="rumah_jarak")
        return [luas, kamar, mandi, usia, jarak]

    # Sisanya adalah dataset Concrete (kuat tekan beton): 8 fitur numerik.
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


def render_probability_bars(model, x_input, label_map: dict | None = None) -> float:
    """Menampilkan progress bar probabilitas untuk setiap kelas.

    Mengembalikan nilai probabilitas tertinggi (dalam persen) sebagai confidence.
    """
    # Tidak semua model punya predict_proba, jadi dicek dulu agar tidak error.
    if not hasattr(model, "predict_proba"):
        return 0.0
    # Probabilitas tiap kelas untuk satu data input.
    proba = model.predict_proba(x_input)[0]
    classes = [label_map.get(c, str(c)) if label_map else str(c) for c in model.classes_]
    # Urutkan dari probabilitas terbesar ke terkecil.
    pairs = sorted(zip(classes, proba), key=lambda x: x[1], reverse=True)

    st.markdown("**Class Probability Distribution**")
    for label, p in pairs:
        c_lbl, c_pct = st.columns([4, 1])
        c_lbl.caption(label)
        c_pct.caption(f"**{p*100:.1f}%**")
        # np.clip memastikan nilai berada di antara 0 dan 1 sesuai syarat st.progress.
        st.progress(float(np.clip(p, 0.0, 1.0)))
    return float(pairs[0][1] * 100)


def render_visualization(group: str, df: pd.DataFrame, fitur: list, data_model: dict, pred_val=None):
    """Menampilkan grafik interaktif Plotly yang disesuaikan dengan dataset dan model.

    Posisi input pengguna ditandai dengan bintang agar mudah dibandingkan dengan data asli.
    """
    # Kasus 1: Iris untuk klasifikasi (dataset punya kolom Species).
    # Titik data diwarnai berdasarkan spesies, input pengguna ditandai bintang.
    if group == "iris" and "Species" in df.columns:
        fig = px.scatter(
            df,
            x="PetalLengthCm",
            y="PetalWidthCm",
            color="Species",
            color_discrete_sequence=PALETTE,
            labels={"PetalLengthCm": "Petal Length (cm)", "PetalWidthCm": "Petal Width (cm)"},
        )
        fig.add_trace(go.Scatter(
            x=[fitur[2]], y=[fitur[3]], mode="markers", name="Input Anda",
            marker=dict(color="#E11D48", size=15, symbol="star", line=dict(width=1.5, color="#0F172A")),
        ))
    # Kasus 2: Iris untuk K-Means (dataset tidak punya label spesies).
    # Label cluster dihitung dulu dengan model, lalu digambar bersama centroid.
    elif group == "iris":
        cols = ["SepalLengthCm", "SepalWidthCm", "PetalLengthCm", "PetalWidthCm"]
        labels = data_model["model"].predict(data_model["scaler"].transform(df[cols].values))
        plot_df = df.copy()
        plot_df["Cluster"] = [data_model["cluster_names"][int(c)] for c in labels]
        fig = px.scatter(
            plot_df, x="PetalLengthCm", y="PetalWidthCm", color="Cluster",
            color_discrete_sequence=PALETTE,
            labels={"PetalLengthCm": "Petal Length (cm)", "PetalWidthCm": "Petal Width (cm)"},
        )
        # Centroid disimpan dalam skala ter-normalisasi, jadi dikembalikan ke skala asli (cm).
        centroids = data_model["scaler"].inverse_transform(data_model["model"].cluster_centers_)
        fig.add_trace(go.Scatter(
            x=centroids[:, 2], y=centroids[:, 3], mode="markers", name="Centroid",
            marker=dict(color="#0F172A", size=12, symbol="x"),
        ))
        fig.add_trace(go.Scatter(
            x=[fitur[2]], y=[fitur[3]], mode="markers", name="Input Anda",
            marker=dict(color="#E11D48", size=16, symbol="star", line=dict(width=1.5, color="#0F172A")),
        ))
    # Kasus 3: Harga Rumah. Sumbu x adalah luas bangunan, sumbu y adalah harga.
    # Bintang menunjukkan hasil prediksi model untuk input pengguna.
    elif group == "rumah":
        fig = px.scatter(
            df, x="luas_m2", y="harga_juta", opacity=0.5,
            color_discrete_sequence=["#4F46E5"],
            labels={"luas_m2": "Luas Bangunan (m²)", "harga_juta": "Harga (Juta Rp)"},
        )
        fig.add_trace(go.Scatter(
            x=[fitur[0]], y=[pred_val], mode="markers", name="Prediksi Anda",
            marker=dict(color="#E11D48", size=15, symbol="star", line=dict(width=1.5, color="#0F172A")),
        ))
    else:
        # Kasus 4: Balance Scale dan Concrete Data.
        # Grafik batang membandingkan nilai input pengguna dengan rata-rata dataset.
        num_cols = [c for c in df.select_dtypes(include="number").columns if c.lower() != "id"][:len(fitur)]
        means = df[num_cols].mean().values
        comp_df = pd.DataFrame({
            "Fitur": [c.split("(")[0].strip()[:18] for c in num_cols] * 2,
            "Nilai": list(fitur) + list(np.round(means, 2)),
            "Kategori": ["Input Anda"] * len(fitur) + ["Rata-rata Dataset"] * len(fitur),
        })
        fig = px.bar(
            comp_df, x="Fitur", y="Nilai", color="Kategori", barmode="group",
            color_discrete_sequence=["#4F46E5", "#CBD5E1"],
        )

    # Pengaturan tampilan umum grafik: margin, tinggi, warna latar, dan posisi legenda.
    fig.update_layout(
        margin=dict(l=10, r=10, t=25, b=10),
        height=340,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#F8FAFC",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    # use_container_width membuat grafik mengikuti lebar kolom tempatnya berada.
    st.plotly_chart(fig, use_container_width=True)


# -------------------------------------------------------------------------
# SIDEBAR NAVIGASI (ML MODEL STUDIO)
# -------------------------------------------------------------------------
st.sidebar.markdown("### ML Model Studio")
st.sidebar.caption("Multi-Algorithm Predictor | Kelompok 8 (3B)")
st.sidebar.divider()

algoritma = st.sidebar.radio(
    "SELECT ALGORITHM",
    [
        "1. K-Nearest Neighbors (KNN)",
        "2. Gaussian Naive Bayes",
        "3. Categorical Naive Bayes",
        "4. Linear Regression",
        "5. K-Means Clustering",
    ],
)

# Dataset hanya dipilih untuk algoritma yang punya lebih dari satu dataset.
# K-Means selalu memakai Iris Cluster, jadi tidak perlu pilihan dataset.
dataset_pilihan = None
if algoritma in ["1. K-Nearest Neighbors (KNN)", "2. Gaussian Naive Bayes", "3. Categorical Naive Bayes"]:
    dataset_pilihan = st.sidebar.selectbox("Pilih Dataset:", ["Balance Scale", "Iris"])
elif algoritma == "4. Linear Regression":
    dataset_pilihan = st.sidebar.selectbox("Pilih Dataset:", ["Harga Rumah", "Concrete Data (Kuat Tekan Beton)"])

# Tentukan konfigurasi model yang aktif berdasarkan pilihan pengguna.
# Setiap cabang mengisi:
#   group      : jenis fitur input yang ditampilkan
#   model_path : lokasi file model .pkl
#   ds_path    : lokasi dataset untuk visualisasi
#   imgs       : gambar evaluasi hasil training beserta keterangannya
if algoritma == "1. K-Nearest Neighbors (KNN)":
    tipe_model = "Classification"
    desc_sidebar = "Instance-based classifier menggunakan jarak Euclidean pada K tetangga terdekat."
    if dataset_pilihan == "Balance Scale":
        group, model_path, ds_path = "balance", "models/knn_balance.pkl", "datasets/balance_scale.csv"
        imgs = [("images/k_knn_balance.png", "Pencarian K Optimal (K=13)"), ("images/cm_knn_balance.png", "Confusion Matrix KNN")]
    else:
        group, model_path, ds_path = "iris", "models/knn_iris.pkl", "datasets/Iris.csv"
        imgs = [("images/k_knn_iris.png", "Pencarian K Optimal (K=5)"), ("images/cm_knn_iris.png", "Confusion Matrix KNN")]
elif algoritma == "2. Gaussian Naive Bayes":
    tipe_model = "Classification"
    desc_sidebar = "Probabilistic classifier berbasis Teorema Bayes dengan asumsi distribusi Gaussian."
    if dataset_pilihan == "Balance Scale":
        group, model_path, ds_path = "balance", "models/gnb_balance.pkl", "datasets/balance_scale.csv"
        imgs = [("images/cm_gnb_balance.png", "Confusion Matrix Gaussian NB")]
    else:
        group, model_path, ds_path = "iris", "models/gnb_iris.pkl", "datasets/Iris.csv"
        imgs = [("images/cm_gnb_iris.png", "Confusion Matrix Gaussian NB")]
elif algoritma == "3. Categorical Naive Bayes":
    tipe_model = "Classification"
    desc_sidebar = "Probabilistic classifier untuk fitur kategorikal maupun numerik terdiskritisasi."
    if dataset_pilihan == "Balance Scale":
        group, model_path, ds_path = "balance", "models/cnb_balance.pkl", "datasets/balance_scale.csv"
        imgs = [("images/cm_cnb_balance.png", "Confusion Matrix Categorical NB")]
    else:
        group, model_path, ds_path = "iris", "models/cnb_iris.pkl", "datasets/Iris.csv"
        imgs = [("images/cm_cnb_iris.png", "Confusion Matrix Categorical NB")]
elif algoritma == "4. Linear Regression":
    tipe_model = "Regression"
    desc_sidebar = "Model regresi linear berganda untuk memprediksi nilai numerik kontinu."
    if dataset_pilihan == "Harga Rumah":
        group, model_path, ds_path = "rumah", "models/linreg_rumah.pkl", "datasets/DatasetHargaRumah.xlsx"
        imgs = [("images/reg_rumah.png", "Actual vs Predicted - Harga Rumah")]
    else:
        group, model_path, ds_path = "concrete", "models/linreg_concrete.pkl", "datasets/Concrete_Data.xls"
        imgs = [("images/reg_concrete.png", "Actual vs Predicted - Kuat Tekan Beton")]
else:
    tipe_model = "Clustering"
    desc_sidebar = "Unsupervised clustering K-Means dengan K=3 optimal berdasarkan Elbow & Silhouette."
    group, model_path, ds_path = "iris", "models/kmeans_iris.pkl", "datasets/IrisCluster.xlsx"
    imgs = [
        ("images/elbow_kmeans.png", "Elbow Method (K=3)"),
        ("images/silhouette_kmeans.png", "Silhouette Analysis (K=2..10)"),
        ("images/scatter_kmeans.png", "Visualisasi Clustering K-Means"),
    ]

st.sidebar.markdown(
    f"""
    <div class="status-card">
        <div style="margin-bottom:8px;">
            <span class="badge-type">{tipe_model}</span>
            <span class="badge-ready">Ready</span>
        </div>
        <div style="font-size:12px;color:#475569;line-height:1.45;">{desc_sidebar}</div>
    </div>
    """,
    unsafe_allow_html=True,
)

# Muat model dan dataset sesuai pilihan di atas (hasilnya di-cache).
data_model = load_model(model_path)
df = load_dataset(ds_path)

# -------------------------------------------------------------------------
# HEADER UTAMA DAN RINGKASAN METRIK (PILLS)
# -------------------------------------------------------------------------
judul_tampil = f"{algoritma.split('. ', 1)[1]} - {dataset_pilihan}" if dataset_pilihan else "K-Means Clustering - Iris Cluster"
# Header dibagi 2 kolom: judul di kiri, ringkasan performa model di kanan.
h_left, h_right = st.columns([6, 4])
with h_left:
    st.markdown(f"## {judul_tampil}")
    st.caption(desc_sidebar)

with h_right:
    # Metrik yang ditampilkan berbeda tergantung jenis model.
    # Klasifikasi: akurasi, nilai K (atau jumlah bin), dan rasio split data.
    if tipe_model == "Classification":
        acc = data_model.get("akurasi_terbaik", data_model.get("akurasi", 0)) * 100
        k_txt = f"K = {data_model['k_terbaik']}" if "k_terbaik" in data_model else ("6 Bins" if "discretizer" in data_model else "Non-K")
        split_txt = f"{data_model['train_ratio']}% : {data_model['test_ratio']}%"
        pills = [f"Akurasi: {acc:.2f}%", k_txt, f"Split: {split_txt}"]
    # Regresi: R2, MAE, dan rasio split data.
    elif tipe_model == "Regression":
        satuan = "Juta" if group == "rumah" else "MPa"
        pills = [f"R²: {data_model['r2']:.4f}", f"MAE: {data_model['mae']:.2f} {satuan}", f"Split: {data_model['train_ratio']}% : {data_model['test_ratio']}%"]
    # Clustering: silhouette score, jumlah cluster, dan jumlah data.
    else:
        pills = [f"Silhouette: {data_model['silhouette_score']:.4f}", f"K = {data_model['n_clusters']} Cluster", f"Data: {data_model['n_total']} (100%)"]

    st.markdown(
        "<div style='text-align:right;padding-top:10px;'>" + "".join(f"<span class='metric-pill'>{p}</span>" for p in pills) + "</div>",
        unsafe_allow_html=True,
    )

# -------------------------------------------------------------------------
# BAGIAN 1: KARTU INPUT FITUR
# -------------------------------------------------------------------------
with st.container(border=True):
    # Baris atas kartu: judul, tombol contoh data, dan tombol reset.
    in_head, in_btn1, in_btn2 = st.columns([5, 2.5, 2.5])
    with in_head:
        st.markdown("#### Input Feature Parameters")
        st.caption("Masukkan nilai fitur secara manual atau gunakan tombol contoh data.")
    with in_btn1:
        # on_click menjalankan fungsi apply_preset sebelum halaman digambar ulang.
        st.button("Fill Sample Data", use_container_width=True, on_click=apply_preset, args=(group, SAMPLES[group]))
    with in_btn2:
        st.button("Reset Inputs", use_container_width=True, on_click=apply_preset, args=(group, DEFAULTS[group]))

    # Tampilkan form input. Hasilnya adalah list nilai fitur yang akan diprediksi.
    fitur = render_inputs(group, use_selectbox=(algoritma == "3. Categorical Naive Bayes" and group == "balance"))
    btn_label = "Assign Cluster" if tipe_model == "Clustering" else "Run Prediction"
    run_pred = st.button(btn_label, type="primary")

# -------------------------------------------------------------------------
# BAGIAN 2: HASIL PREDIKSI DAN VISUALISASI MODEL (LEBAR KOLOM 5 : 7)
# -------------------------------------------------------------------------
col_out, col_viz = st.columns([5, 7])

with col_out:
    with st.container(border=True):
        st.markdown("#### Prediction Output")

        # pred_numeric hanya terisi untuk model regresi, dipakai untuk menandai grafik.
        pred_numeric = None

        # --- Klasifikasi ---
        if tipe_model == "Classification":
            # Data input harus diproses sama seperti saat training:
            # scaler (normalisasi), discretizer (pengelompokan ke bin), atau tanpa proses.
            if "scaler" in data_model:
                x_in = data_model["scaler"].transform([fitur])
            elif "discretizer" in data_model:
                x_in = data_model["discretizer"].transform([fitur]).astype(int)
            else:
                x_in = [fitur]

            # Model memprediksi kelas, lalu diubah ke label yang mudah dibaca.
            hasil = data_model["model"].predict(x_in)[0]
            hasil_label = BALANCE_LABEL_MAP.get(hasil, hasil) if group == "balance" else str(hasil)

            st.markdown(
                f"""
                <div class="result-banner">
                    <div class="result-kicker">Predicted Class</div>
                    <div class="result-value">{hasil_label}</div>
                    <div class="result-note">Live Inference | {data_model['n_train']} train / {data_model['n_test']} test</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            # Tampilkan probabilitas tiap kelas dan ambil nilai tertinggi sebagai confidence.
            conf = render_probability_bars(data_model["model"], x_in, BALANCE_LABEL_MAP if group == "balance" else None)
            meta_txt = f"Confidence: {conf:.1f}%"

        # --- Regresi ---
        elif tipe_model == "Regression":
            # Model regresi dilatih dengan nama kolom, jadi input dibuat sebagai DataFrame
            # dengan nama kolom yang sama.
            input_df = pd.DataFrame([fitur], columns=data_model["features"])
            pred_numeric = float(data_model["model"].predict(input_df).ravel()[0])
            hasil_str = f"Rp {pred_numeric:,.2f} Juta" if group == "rumah" else f"{pred_numeric:.2f} MPa"

            st.markdown(
                f"""
                <div class="result-banner">
                    <div class="result-kicker">Estimated Value</div>
                    <div class="result-value">{hasil_str}</div>
                    <div class="result-note">R² = {data_model['r2']:.4f} | RMSE = {data_model['rmse']:.2f}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            # Regresi linear bisa menghasilkan nilai negatif jika input jauh dari data latih.
            if pred_numeric < 0:
                st.warning("Nilai negatif muncul karena kombinasi input berada di luar rentang data latih.")
            meta_txt = f"Features: {len(data_model['features'])}"

        # --- Clustering (K-Means) ---
        else:
            # Normalisasi input, lalu cari cluster terdekat.
            x_in = data_model["scaler"].transform([fitur])
            cid = int(data_model["model"].predict(x_in)[0])
            # Jarak Euclidean dari input ke pusat (centroid) cluster yang terpilih.
            jarak = float(np.linalg.norm(x_in[0] - data_model["model"].cluster_centers_[cid]))
            nama_cluster = data_model["cluster_names"][cid]

            st.markdown(
                f"""
                <div class="result-banner">
                    <div class="result-kicker">Assigned Cluster</div>
                    <div class="result-value">{nama_cluster}</div>
                    <div class="result-note">Jarak ke Centroid: {jarak:.4f} | Inertia: {data_model['inertia']:.4f}</div>
                </div>
                """,
                unsafe_allow_html=True,
            )
            meta_txt = f"K={data_model['n_clusters']} | Euclidean"

        st.markdown(
            f"""
            <div class="engine-footer">
                <span>Inference Engine</span>
                <span class="engine-meta">{meta_txt}</span>
            </div>
            """,
            unsafe_allow_html=True,
        )

with col_viz:
    with st.container(border=True):
        st.markdown("#### Model Visualization")
        st.caption("Visualisasi sebaran data dengan posisi input Anda yang ditandai secara interaktif.")
        render_visualization(group, df, fitur, data_model, pred_val=pred_numeric)

# -------------------------------------------------------------------------
# BAGIAN 3: DATASET DAN RINGKASAN MODEL (PANEL YANG BISA DILIPAT)
# -------------------------------------------------------------------------
with st.expander("Dataset & Feature Reference"):
    st.caption(f"Total baris: **{df.shape[0]}** | Total kolom: **{df.shape[1]}**")
    # Tampilkan 10 baris pertama dataset sebagai gambaran isi data.
    st.dataframe(df.head(10), use_container_width=True)

    if algoritma == "5. K-Means Clustering":
        st.markdown("**Evaluasi Inertia vs. Silhouette Score (K = 1..10)**")
        st.dataframe(pd.DataFrame(data_model["eval_table"]), use_container_width=True, hide_index=True)

    st.markdown("**Grafik Evaluasi Training**")
    # Gambar evaluasi ditata maksimal 2 kolom, bergantian kiri dan kanan.
    img_cols = st.columns(min(len(imgs), 2))
    for i, (rel_img, caption) in enumerate(imgs):
        img_cols[i % len(img_cols)].image(str(BASE_DIR / rel_img), caption=caption, use_container_width=True)

# Tabel ringkasan performa seluruh model yang sudah dilatih (nilai ditulis manual sesuai hasil training).
with st.expander("Ringkasan Performa Seluruh Model (9 Model)"):
    ringkasan_df = pd.DataFrame([
        {"Algoritma": "KNN", "Dataset": "Balance Scale", "Parameter": "K = 13", "Split": "80% : 20%", "Performa": "Akurasi 93.60%"},
        {"Algoritma": "KNN", "Dataset": "Iris", "Parameter": "K = 5", "Split": "80% : 20%", "Performa": "Akurasi 100.00%"},
        {"Algoritma": "Gaussian NB", "Dataset": "Balance Scale", "Parameter": "Non-K", "Split": "80% : 20%", "Performa": "Akurasi 93.60%"},
        {"Algoritma": "Gaussian NB", "Dataset": "Iris", "Parameter": "Non-K", "Split": "70% : 30%", "Performa": "Akurasi 100.00%"},
        {"Algoritma": "Categorical NB", "Dataset": "Balance Scale", "Parameter": "Non-K", "Split": "80% : 20%", "Performa": "Akurasi 95.20%"},
        {"Algoritma": "Categorical NB", "Dataset": "Iris", "Parameter": "6 Bins", "Split": "70% : 30%", "Performa": "Akurasi 97.78%"},
        {"Algoritma": "Linear Regression", "Dataset": "Harga Rumah", "Parameter": "Non-K", "Split": "80% : 20%", "Performa": "R² 0.9360 (MAE 71.82 Juta)"},
        {"Algoritma": "Linear Regression", "Dataset": "Concrete Data", "Parameter": "Non-K", "Split": "80% : 20%", "Performa": "R² 0.5801 (MAE 8.90 MPa)"},
        {"Algoritma": "K-Means", "Dataset": "Iris Cluster", "Parameter": "K = 3", "Split": "100% Data", "Performa": "Silhouette 0.5043"},
    ])
    st.dataframe(ringkasan_df, use_container_width=True, hide_index=True)
