
"""GeneWeaver - GPU-Accelerated CRISPR Alignment Engine (Streamlit entry point).

Run:  streamlit run app.py
"""
import streamlit as st

import config

st.set_page_config(page_title=f"{config.APP_NAME} · CRISPR Engine", page_icon="🧬", layout="wide")

from backend.gpu_engine import detect_gpu  # noqa: E402
from frontend import (analysis_page, dashboard, history_page, performance_page, reports_page,  # noqa: E402
                      results_page, ui)

ui.inject_css()

PAGES = {
    "Overview": dashboard.render,
    "Sequence Analysis": analysis_page.render,
    "Alignment Results": results_page.render_alignment,
    "Off-Target Analysis": results_page.render_offtarget,
    "GPU Performance": performance_page.render,
    "Analysis History": history_page.render,
    "Reports": reports_page.render,
}

with st.sidebar:
    st.markdown(f"## 🧬 {config.APP_NAME}")
    st.caption(config.APP_SUBTITLE + f"  ·  v{config.APP_VERSION}")
    page = st.radio("Navigation", list(PAGES), label_visibility="collapsed", key="nav")
    gpu = detect_gpu()
    st.divider()
    st.markdown(ui.badge("GPU: " + gpu.device_name if gpu.available else "CPU-only mode", gpu.available),
                unsafe_allow_html=True)
    if not gpu.available:
        st.caption(gpu.reason)
    st.caption("Results are computational candidate predictions, not validated biology.")

try:
    PAGES[page]()
except Exception as exc:  # noqa: BLE001 - never show a raw crash to the user
    st.error(f"Something went wrong on this page: {type(exc).__name__}: {exc}")
    st.exception(exc)
