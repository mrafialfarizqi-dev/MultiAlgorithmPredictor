# Membuat grafik Plotly untuk membandingkan input dengan data.

import numpy as np
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from src.config import PALETTE


def render_visualization(group: str, df: pd.DataFrame, fitur: list, data_model: dict, pred_val=None):
    # iris untuk klasifikasi, titik diwarnai per spesies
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
    # iris untuk k-means, label cluster dihitung dari model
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
        centroids = data_model["scaler"].inverse_transform(data_model["model"].cluster_centers_)
        fig.add_trace(go.Scatter(
            x=centroids[:, 2], y=centroids[:, 3], mode="markers", name="Centroid",
            marker=dict(color="#0F172A", size=12, symbol="x"),
        ))
        fig.add_trace(go.Scatter(
            x=[fitur[2]], y=[fitur[3]], mode="markers", name="Input Anda",
            marker=dict(color="#E11D48", size=16, symbol="star", line=dict(width=1.5, color="#0F172A")),
        ))
    # harga rumah, bintang adalah hasil prediksi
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
    # balance scale dan concrete, input dibandingkan dengan rata-rata dataset
    else:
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

    fig.update_layout(
        margin=dict(l=10, r=10, t=25, b=10),
        height=340,
        paper_bgcolor="rgba(0,0,0,0)",
        plot_bgcolor="#F8FAFC",
        legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="right", x=1),
    )
    st.plotly_chart(fig, use_container_width=True)


def render_visualization_card(cfg: dict, df: pd.DataFrame, fitur: list, data_model: dict, pred_numeric=None):
    with st.container(border=True):
        st.markdown("#### Model Visualization")
        st.caption("Visualisasi sebaran data dengan posisi input Anda yang ditandai secara interaktif.")
        render_visualization(cfg["group"], df, fitur, data_model, pred_val=pred_numeric)
