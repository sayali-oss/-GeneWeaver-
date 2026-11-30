"""Shared UI helpers: CSS, cards, plotting wrappers, session helpers."""
from __future__ import annotations

import pandas as pd
import streamlit as st

import config

CSS = """
<style>
html, body, [class*="css"] { font-family: 'Inter', 'Segoe UI', system-ui, sans-serif; }
.block-container { padding-top: 1.6rem; max-width: 1250px; }
.gw-title { font-size: 1.9rem; font-weight: 700; letter-spacing: -0.5px; margin: 0; }
.gw-sub { opacity: .7; margin: 0 0 1rem 0; }
.gw-card { background: rgba(128,128,128,.08); border: 1px solid rgba(128,128,128,.25);
           border-radius: 12px; padding: 14px 16px; height: 100%; }
.gw-card .lbl { font-size: .74rem; text-transform: uppercase; letter-spacing: .06em; opacity: .65; }
.gw-card .val { font-size: 1.65rem; font-weight: 700; line-height: 1.25; }
.gw-card .sub { font-size: .78rem; opacity: .65; }
.gw-badge { display:inline-block; padding: 2px 10px; border-radius: 999px; font-size: .78rem; font-weight: 600; }
.gw-ok   { background: rgba(16,185,129,.18); color: #10b981; border: 1px solid rgba(16,185,129,.4); }
.gw-warn { background: rgba(245,158,11,.16); color: #f59e0b; border: 1px solid rgba(245,158,11,.4); }
.gw-note { border-left: 4px solid #0F766E; background: rgba(15,118,110,.08); padding: 8px 12px;
           border-radius: 6px; font-size: .85rem; margin: .4rem 0; }
.aln-block { font-family: 'JetBrains Mono', Consolas, 'Courier New', monospace; font-size: 1.05rem;
             background: rgba(128,128,128,.08); padding: 12px 14px; border-radius: 10px;
             line-height: 1.5; overflow-x: auto; white-space: nowrap; }
.aln-match { color: #10b981; } .aln-mismatch { color: #ef4444; font-weight: 700; background: rgba(239,68,68,.15); }
.aln-gap { color: #f59e0b; font-weight: 700; }
.seq-mono { font-family: Consolas, 'Courier New', monospace; }
</style>
"""

TEAL = "#0F766E"
PALETTE = ["#0F766E", "#F59E0B", "#6366F1", "#EF4444", "#10B981", "#8B5CF6"]


def inject_css():
    st.markdown(CSS, unsafe_allow_html=True)


def header(title: str, sub: str = ""):
    st.markdown(f'<p class="gw-title">{title}</p><p class="gw-sub">{sub}</p>', unsafe_allow_html=True)


def card(label: str, value, sub: str = ""):
    st.markdown(f'<div class="gw-card"><div class="lbl">{label}</div><div class="val">{value}</div>'
                f'<div class="sub">{sub}</div></div>', unsafe_allow_html=True)


def badge(text: str, ok: bool) -> str:
    return f'<span class="gw-badge {"gw-ok" if ok else "gw-warn"}">{text}</span>'


def note(text: str):
    st.markdown(f'<div class="gw-note">{text}</div>', unsafe_allow_html=True)


def disclaimer():
    note("<b>Computational candidate predictions.</b> " + config.DISCLAIMER)


def plot(fig, key=None):
    fig.update_layout(margin=dict(l=10, r=10, t=40, b=10), colorway=PALETTE,
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)")
    try:
        st.plotly_chart(fig, width="stretch", key=key)
    except TypeError:                                   # older Streamlit
        st.plotly_chart(fig, use_container_width=True, key=key)


def table(df: pd.DataFrame, **kw):
    try:
        return st.dataframe(df, width="stretch", hide_index=True, **kw)
    except TypeError:
        return st.dataframe(df, use_container_width=True, hide_index=True, **kw)


def get_current():
    """Current analysis from the session, else the most recent stored analysis."""
    if st.session_state.get("current"):
        return st.session_state["current"]
    try:
        from database import database as db
        res = db.latest_analysis()
        if res:
            st.session_state["current"] = res
        return res
    except Exception:  # noqa: BLE001
        return None


def candidates_df(results: dict) -> pd.DataFrame:
    cols = ["rank", "guide_id", "reference", "strand", "start", "end", "pam_seq", "pam_ok", "mismatches",
            "mismatch_positions", "seed_mismatches", "similarity_score", "alignment_score", "classification"]
    if not results["candidates"]:
        return pd.DataFrame(columns=cols)
    df = pd.DataFrame(results["candidates"])[cols].copy()
    df["mismatch_positions"] = df["mismatch_positions"].apply(lambda v: ", ".join(map(str, v)) or "-")
    return df
