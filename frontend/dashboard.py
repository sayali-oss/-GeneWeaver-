"""PAGE 1 - Overview dashboard."""
import pandas as pd
import plotly.express as px
import streamlit as st

import config
from backend.gpu_engine import detect_gpu
from database import database as db
from frontend import ui


def run_sample():
    from backend.pipeline import run_analysis
    from backend.sequence_loader import load_fasta_file, load_guides_text
    refs = load_fasta_file(config.DATA_DIR / "sample_reference.fasta")
    guides = load_guides_text((config.DATA_DIR / "sample_guides.fasta").read_text())
    with st.spinner("Running sample analysis…"):
        res = run_analysis(refs.records, guides.records, max_mismatches=4, name="Sample dataset analysis")
    st.session_state["current"] = res
    return res


def render():
    ui.header("Overview", "Live analysis statistics, engine status and the latest run")
    gpu = detect_gpu()
    stats = db.aggregate_stats()
    latest = ui.get_current()

    c = st.columns(4)
    with c[0]: ui.card("Sequences analyzed", f"{stats['refs']:,}", f"across {stats['n']} analyses")
    with c[1]: ui.card("Guide sequences", f"{stats['guides']:,}", "total guide runs")
    with c[2]: ui.card("Candidate targets", f"{stats['targets']:,}", "perfect match + PAM")
    with c[3]: ui.card("Off-target candidates", f"{stats['offs']:,}", "PAM-compatible, ≥1 mismatch")
    st.write("")
    c = st.columns(4)
    with c[0]: ui.card("Avg alignment score", f"{stats['avg_score']:.1f}", "Needleman-Wunsch")
    with c[1]:
        ui.card("GPU status", ui.badge("CUDA GPU ready" if gpu.available else "CPU-only mode", gpu.available),
                gpu.device_name if gpu.available else "no CUDA GPU detected")
    with c[2]: ui.card("Latest analysis", latest["timestamp"][5:16].replace("T", " ") if latest else "—",
                       latest["name"] if latest else "none yet")
    with c[3]: ui.card("Processing time", f"{latest['timings']['total_s']:.3f} s" if latest else "—",
                       f"engine: {latest['engine']['used'].upper()}" if latest else "")
    st.write("")

    if not latest:
        ui.note("No analyses yet. Go to <b>Sequence Analysis</b> to upload data, or run the bundled "
                "synthetic sample dataset right now.")
        if st.button("▶ Run sample analysis", type="primary"):
            run_sample()
            st.rerun()
        return

    left, right = st.columns([3, 2])
    with left:
        st.subheader("Latest analysis – candidates by mismatch count")
        df = ui.candidates_df(latest)
        if len(df):
            cnt = df.groupby(["mismatches", "guide_id"]).size().reset_index(name="count")
            fig = px.bar(cnt, x="mismatches", y="count", color="guide_id", barmode="group")
            fig.update_xaxes(dtick=1, title="Mismatches")
            ui.plot(fig, key="ov_bar")
        else:
            st.info("The latest analysis found no candidate sites with its settings.")
    with right:
        st.subheader("Latest run")
        t = latest["timings"]
        info = pd.DataFrame({"Item": ["Name", "System / PAM", "Engine used", "References / guides",
                                      "Scan time (s)", "Windows scanned", "Saved to history"],
                             "Value": [str(v) for v in [latest["name"], f"{latest['config']['system']} / {latest['config']['pam']}",
                                       latest["engine"]["used"].upper(), f"{latest['summary']['n_references']} / {latest['summary']['n_guides']}",
                                       t["scan_s"], f"{t['windows_scanned']:,}", "yes" if latest.get("saved", True) else "NO"]]})
        ui.table(info)
    if latest["engine"]["fallback_reason"]:
        ui.note("Engine note: " + latest["engine"]["fallback_reason"])
    ui.disclaimer()
