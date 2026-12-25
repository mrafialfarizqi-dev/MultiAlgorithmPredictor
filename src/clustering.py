# Halaman Clustering DBSCAN, data diproses sekaligus (batch) dan dikelompokkan ulang setiap pengaturan berubah.

import pandas as pd
import plotly.express as px
import streamlit as st
from sklearn.cluster import DBSCAN
from sklearn.decomposition import PCA
from sklearn.metrics import silhouette_score
from sklearn.preprocessing import StandardScaler


def render_clustering(data_model: dict, df: pd.DataFrame):
    fitur = data_model["features"]

    st.info(
        "DBSCAN tidak punya fungsi predict. Aplikasi ini memproses seluruh data sekaligus "
        "dan mengelompokkannya ulang setiap pengaturan berubah, jadi satu data baru "
        "tidak bisa langsung ditebak clusternya."
    )

    with st.container(border=True):
        st.markdown("#### Pengaturan DBSCAN")
        file = st.file_uploader("Upload CSV lain (opsional, harus punya enam kolom belanja)", type="csv")
        kolom1, kolom2 = st.columns(2)
        eps = kolom1.slider("eps (radius tetangga)", 0.1, 3.0, float(data_model["eps"]), step=0.1)
        min_samples = kolom2.slider("min_samples", 2, 20, int(data_model["min_samples"]))
        st.caption(
            f"Hasil di notebook: eps {data_model['eps']}, min_samples {data_model['min_samples']}, "
            f"{data_model['n_cluster']} cluster, {data_model['n_noise']} noise, "
            f"Silhouette {data_model['silhouette']:.4f}"
        )

    if file is not None:
        try:
            df = pd.read_csv(file)
        except pd.errors.EmptyDataError:
            st.error("File CSV kosong.")
            return
        kurang = [k for k in fitur if k not in df.columns]
        if kurang:
            st.error(f"Kolom berikut tidak ditemukan: {', '.join(kurang)}")
            return
        df = df.dropna(subset=fitur).reset_index(drop=True)
        if len(df) < 2:
            st.error("Minimal harus ada dua baris data.")
            return
        if df[fitur].select_dtypes(include="number").shape[1] != len(fitur):
            st.error("Enam kolom belanja harus berisi angka.")
            return

    # data distandarkan dulu karena DBSCAN memakai jarak
    z = StandardScaler().fit_transform(df[fitur])
    label = DBSCAN(eps=eps, min_samples=min_samples).fit_predict(z)

    hasil = df.copy()
    hasil["Cluster"] = ["Noise" if x == -1 else f"Cluster {x}" for x in label]

    n_cluster = len(set(label)) - (1 if -1 in label else 0)
    n_noise = int((label == -1).sum())

    # Silhouette butuh minimal dua cluster dan dihitung tanpa noise
    silhouette = None
    if n_cluster >= 2:
        bukan_noise = label != -1
        silhouette = silhouette_score(z[bukan_noise], label[bukan_noise])

    m1, m2, m3, m4 = st.columns(4)
    m1.metric("Jumlah Cluster", n_cluster)
    m2.metric("Jumlah Noise", f"{n_noise} ({n_noise / len(df) * 100:.1f}%)")
    m3.metric("Silhouette Score", f"{silhouette:.4f}" if silhouette is not None else "Tidak dihitung")
    m4.metric("Total Data", len(df))

    tab_grafik, tab_ringkasan, tab_tabel = st.tabs(["Visualisasi", "Ringkasan Cluster", "Tabel Hasil"])

    with tab_grafik:
        # PCA hanya untuk menggambar di 2 dimensi, clustering tetap memakai enam fitur
        pca = PCA(n_components=2).fit(z)
        titik = pca.transform(z)
        plot = pd.DataFrame({"PC1": titik[:, 0], "PC2": titik[:, 1], "Cluster": hasil["Cluster"]})
        plot[fitur] = df[fitur].values
        fig = px.scatter(
            plot, x="PC1", y="PC2", color="Cluster", hover_data=fitur,
            category_orders={"Cluster": sorted(plot["Cluster"].unique())},
            color_discrete_map={"Noise": "#999999"},
        )
        fig.update_layout(height=420, margin=dict(l=10, r=10, t=25, b=10))
        st.plotly_chart(fig, use_container_width=True)
        st.caption(f"Dua komponen utama menjelaskan {pca.explained_variance_ratio_.sum() * 100:.1f}% variasi data.")

    with tab_ringkasan:
        st.markdown("**Rata-rata belanja tiap cluster**")
        ringkas = hasil.groupby("Cluster")[fitur].mean().round(0)
        ringkas.insert(0, "Jumlah", hasil["Cluster"].value_counts())
        st.dataframe(ringkas, use_container_width=True)

        # Channel dan Region tidak dipakai membentuk cluster, hanya membantu menafsirkan
        for kolom in ["Channel", "Region"]:
            if kolom in hasil.columns:
                st.markdown(f"**Sebaran {kolom} per cluster**")
                st.dataframe(pd.crosstab(hasil["Cluster"], hasil[kolom]), use_container_width=True)

    with tab_tabel:
        st.dataframe(hasil, use_container_width=True)
        st.download_button("Unduh hasil (CSV)", hasil.to_csv(index=False), "hasil_dbscan.csv", "text/csv")