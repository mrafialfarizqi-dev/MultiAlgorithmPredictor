# Membuat grafik interaktif Plotly yang menandai posisi input pengguna.

import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st


def render_visualization(cfg: dict, df: pd.DataFrame, fitur: list, hasil_angka):
    kode = cfg["kode_dataset"]

    if kode == "iris":
        # titik data diwarnai per spesies, bintang adalah input pengguna
        fig = px.scatter(
            df, x="PetalLengthCm", y="PetalWidthCm", color="Species",
            labels={"PetalLengthCm": "Petal Length (cm)", "PetalWidthCm": "Petal Width (cm)"},
        )
        fig.add_trace(go.Scatter(
            x=[fitur[2]], y=[fitur[3]], mode="markers", name="Input Anda",
            marker=dict(color="red", size=15, symbol="star"),
        ))
    elif kode == "banknote":
        # titik data diwarnai per kelas, bintang adalah input pengguna
        data = df.assign(Kelas=df["class"].astype(str))
        fig = px.scatter(
            data, x="variance", y="skewness", color="Kelas", opacity=0.6,
            color_discrete_map={"0": "#636EFA", "1": "#00CC96"},
            category_orders={"Kelas": ["0", "1"]},
        )
        fig.add_trace(go.Scatter(
            x=[fitur[0]], y=[fitur[1]], mode="markers", name="Input Anda",
            marker=dict(color="red", size=15, symbol="star"),
        ))
    elif kode == "rumah":
        # bintang adalah hasil prediksi harga
        fig = px.scatter(
            df, x="luas_m2", y="harga_juta", opacity=0.5,
            labels={"luas_m2": "Luas Bangunan (m²)", "harga_juta": "Harga (Juta Rp)"},
        )
        fig.add_trace(go.Scatter(
            x=[fitur[0]], y=[hasil_angka], mode="markers", name="Prediksi Anda",
            marker=dict(color="red", size=15, symbol="star"),
        ))
    else:
        # balance scale dan concrete: input dibandingkan dengan rata-rata dataset
        kolom = df.select_dtypes(include="number").columns[:len(fitur)]
        rata_rata = df[kolom].mean().round(2)
        nama = [k.split("(")[0].strip() for k in kolom]
        data = pd.DataFrame({
            "Fitur": nama * 2,
            "Nilai": list(fitur) + list(rata_rata),
            "Kategori": ["Input Anda"] * len(fitur) + ["Rata-rata Dataset"] * len(fitur),
        })
        fig = px.bar(data, x="Fitur", y="Nilai", color="Kategori", barmode="group")

    fig.update_layout(
        height=340,
        margin=dict(l=10, r=10, t=25, b=10),
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig, use_container_width=True)
