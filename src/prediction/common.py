# Komponen tampilan hasil yang dipakai bersama oleh semua jenis prediksi.

import streamlit as st


def render_result_banner(kicker: str, value: str, note: str):
    st.markdown(
        f"""
        <div class="result-banner">
            <div class="result-kicker">{kicker}</div>
            <div class="result-value">{value}</div>
            <div class="result-note">{note}</div>
        </div>
        """,
        unsafe_allow_html=True,
    )


def render_engine_footer(meta_txt: str):
    st.markdown(
        f"""
        <div class="engine-footer">
            <span>Inference Engine</span>
            <span class="engine-meta">{meta_txt}</span>
        </div>
        """,
        unsafe_allow_html=True,
    )
