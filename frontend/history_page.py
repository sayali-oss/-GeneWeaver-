"""PAGE 6 - Analysis history."""
import pandas as pd
import streamlit as st

import config
from database import database as db
from frontend import ui


def render():
    ui.header("Analysis History", "Every completed analysis is stored in a local SQLite database")
    c1, c2, c3 = st.columns([2, 1, 1])
    q = c1.text_input("Search (name, reference or guide ID)")
    eng = c2.selectbox("Engine", ["", "cpu", "gpu"], format_func=lambda x: x.upper() or "All")
    sysf = c3.selectbox("System", [""] + list(config.CRISPR_SYSTEMS), format_func=lambda x: x or "All")
    rows = db.list_analyses(q, eng, sysf)
    if not rows:
        st.info("No stored analyses match. Run one on the Sequence Analysis page.")
        return
    df = pd.DataFrame(rows)
    ui.table(df.rename(columns={"total_s": "time_s", "avg_alignment_score": "avg_aln"})
               [["timestamp", "name", "system", "engine_used", "reference_ids", "guide_ids", "total_bp",
                 "perfect_targets", "off_targets", "avg_aln", "time_s"]])
    st.subheader("View a previous result")
    pick = st.selectbox("Analysis", rows, format_func=lambda r: f"{r['timestamp']} · {r['name']} ({r['engine_used'].upper()})")
    b1, b2, _ = st.columns([1, 1, 3])
    if b1.button("Load into session", type="primary"):
        st.session_state["current"] = db.get_analysis(pick["id"])
        st.success("Loaded. Open Alignment Results / Off-Target Analysis / Reports to view it.")
    if b2.button("Delete record"):
        db.delete_analysis(pick["id"])
        if st.session_state.get("current", {}) and st.session_state["current"].get("id") == pick["id"]:
            st.session_state.pop("current")
        st.rerun()
    res = db.get_analysis(pick["id"])
    if res:
        s = res["summary"]
        st.markdown(f"**Inputs:** {', '.join(r['id'] + f' ({r['length']:,} bp)' for r in res['references'])}  \n"
                    f"**Guides:** {', '.join(g['id'] for g in res['guides'])}  \n"
                    f"**Result:** {s['perfect_targets']} perfect-match, {s['off_targets']} off-target candidates; "
                    f"avg alignment score {s['avg_alignment_score']}")
        ui.table(ui.candidates_df(res).head(50))
