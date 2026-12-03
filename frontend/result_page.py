"""PAGE 3 (Alignment results) and PAGE 4 (Off-target analysis)."""
import pandas as pd
import plotly.express as px
import plotly.graph_objects as go
import streamlit as st

from backend.alignment_engine import Alignment, alignment_to_html
from frontend import ui


def _no_data():
    st.info("No analysis available yet – run one on the **Sequence Analysis** page (or the sample on Overview).")


def _label(c):
    return (f"#{c['rank']} · {c['guide_id']} · {c['reference']} {c['strand']} "
            f"{c['start']}-{c['end']} · {c['mismatches']} mm")


def _pam_map(res, ref_id, key):
    ref = next(r for r in res["references"] if r["id"] == ref_id)
    fig = go.Figure()
    pam = [p for p in res["pam_sites"] if p["reference"] == ref_id]
    for strand, y, col in (("+", 1, "#94a3b8"), ("-", -1, "#cbd5e1")):
        xs = [p["start"] for p in pam if p["strand"] == strand]
        fig.add_trace(go.Scatter(x=xs, y=[y] * len(xs), mode="markers", name=f"PAM {strand}",
                                 marker=dict(symbol="line-ns", size=9, color=col, line=dict(width=1, color=col))))
    cs = [c for c in res["candidates"] if c["reference"] == ref_id]
    for pam_ok, col, nm in ((True, "#0F766E", "Candidate (PAM ok)"), (False, "#EF4444", "Candidate (no PAM)")):
        sub = [c for c in cs if c["pam_ok"] == pam_ok]
        if sub:
            fig.add_trace(go.Scatter(
                x=[c["start"] for c in sub], y=[1.4 if c["strand"] == "+" else -1.4 for c in sub], mode="markers",
                name=nm, marker=dict(size=[12 + 2 * (6 - min(c["mismatches"], 6)) for c in sub], color=col),
                text=[_label(c) for c in sub], hovertemplate="%{text}<extra></extra>"))
    fig.update_yaxes(tickvals=[-1, 1], ticktext=["− strand", "+ strand"], range=[-2.2, 2.2])
    fig.update_xaxes(title=f"Position on {ref_id} (bp, length {ref['length']:,})", range=[0, ref["length"]])
    fig.update_layout(height=320, title="PAM sites and candidate locations")
    ui.plot(fig, key=key)


def render_alignment():
    ui.header("Alignment Results", "Guide vs reference alignments, mismatches, PAM and positions")
    res = ui.get_current()
    if not res:
        return _no_data()
    cands = [c for c in res["candidates"] if c.get("alignment")]
    st.caption(f"Analysis: **{res['name']}** · engine **{res['engine']['used'].upper()}** · "
               f"PAM {res['config']['pam']} ({res['config']['system']})")
    if not cands:
        st.warning("No candidate sites were found, so there is nothing to align. "
                   "Try raising the mismatch limit or check the guide/reference.")
        _pam_overview(res)
        return
    sel = st.selectbox("Candidate site", range(len(cands)), format_func=lambda i: _label(cands[i]))
    c = cands[sel]
    aln = Alignment(**c["alignment"])
    m = st.columns(6)
    with m[0]: ui.card("NW score", c["alignment_score"], "global alignment")
    with m[1]: ui.card("SW score", c["sw_score"], "local, ±3 nt flank")
    with m[2]: ui.card("Identity", f"{aln.identity}%", f"{aln.matches}/{aln.length} columns")
    with m[3]: ui.card("Strand", "forward (+)" if c["strand"] == "+" else "reverse (−)", c["reference"])
    with m[4]: ui.card("Mismatches", c["mismatches"], f"seed: {c['seed_mismatches']}")
    with m[5]: ui.card("PAM", c["pam_seq"], "✔ compatible" if c["pam_ok"] else "✘ not compatible")
    st.write("")
    st.markdown(alignment_to_html(aln), unsafe_allow_html=True)
    st.caption("green = match · red = mismatch · amber = gap")
    st.markdown(f"**Mismatch positions (guide 5'→3', 1-based):** {c['mismatch_positions'] or 'none'}  \n"
                f"**Protospacer:** {c['reference']}:{c['start']}–{c['end']} ({c['strand']}) · "
                f"**PAM:** {c['pam_seq']} at {c['pam_start']}–{c['pam_end']}")
    st.subheader("PAM & candidate map")
    _pam_map(res, c["reference"], "pam_map_a")
    st.subheader("All candidate alignments")
    ui.table(ui.candidates_df(res))
    ui.disclaimer()


def _pam_overview(res):
    ps = pd.DataFrame(res["pam_summary"]).rename(columns={"+": "PAM sites (+)", "-": "PAM sites (−)"})
    ui.table(ps[["reference", "pam", "PAM sites (+)", "PAM sites (−)"]])


def render_offtarget():
    ui.header("Off-Target Analysis", "Ranked computational off-target candidates with transparent scoring")
    res = ui.get_current()
    if not res:
        return _no_data()
    ui.disclaimer()
    df = ui.candidates_df(res)
    if df.empty:
        st.warning("No candidate sites found with the chosen settings.")
        return
    f1, f2, f3 = st.columns(3)
    g = f1.multiselect("Guide", sorted(df["guide_id"].unique()), default=sorted(df["guide_id"].unique()))
    mmax = f2.slider("Show up to N mismatches", 0, int(df["mismatches"].max()), int(df["mismatches"].max()))
    only_pam = f3.checkbox("PAM-compatible only", value=True)
    view = df[df["guide_id"].isin(g) & (df["mismatches"] <= mmax)]
    if only_pam:
        view = view[view["pam_ok"]]
    s = res["summary"]
    m = st.columns(4)
    with m[0]: ui.card("Perfect-match targets", s["perfect_targets"], "0 mm + PAM")
    with m[1]: ui.card("Off-target candidates", s["off_targets"], "≥1 mm + PAM")
    with m[2]: ui.card("Without PAM", s["off_targets_no_pam"], "only if PAM not required")
    with m[3]: ui.card("Shown", len(view), "after filters")
    if s["truncated"]:
        st.warning("Candidate list was truncated (too many hits). Lower the mismatch limit for a complete list.")
    st.write("")
    ui.table(view)
    if len(view):
        cnt = view.groupby(["mismatches", "reference"]).size().reset_index(name="sites")
        fig = px.bar(cnt, x="mismatches", y="sites", color="reference", barmode="stack",
                     title="Candidate sites by mismatch count")
        fig.update_xaxes(dtick=1)
        ui.plot(fig, key="ot_bar")
        # mismatch position heat-strip
        L = len(res["guides"][0]["dna"])
        counts = [0] * L
        for c in res["candidates"]:
            if c["guide_id"] in g and c["mismatches"] > 0 and (c["pam_ok"] or not only_pam):
                for p in c["mismatch_positions"]:
                    if p <= L: counts[p - 1] += 1
        fig2 = px.bar(x=list(range(1, L + 1)), y=counts, title="Mismatch positions across candidates (guide 5'→3')")
        fig2.update_xaxes(title="Guide position", dtick=1); fig2.update_yaxes(title="Mismatches")
        ui.plot(fig2, key="ot_pos")

        st.subheader("Detailed sequence comparison")
        cands = [c for c in res["candidates"] if c["guide_id"] in g and c["mismatches"] <= mmax and c.get("alignment")
                 and (c["pam_ok"] or not only_pam)]
        if cands:
            i = st.selectbox("Candidate", range(len(cands)), format_func=lambda k: _label(cands[k]), key="ot_sel")
            c = cands[i]
            st.markdown(alignment_to_html(Alignment(**c["alignment"])), unsafe_allow_html=True)
            ui.note("<b>Why this rank?</b> " + c["explanation"])
    with st.expander("How candidates are scored and ranked"):
        st.markdown(
            "- **Similarity score (0–100)** = 100 × (1 − Σ weight of mismatched positions / Σ weight of all positions). "
            "PAM-proximal *seed* positions weigh 2.0, others 1.0.\n"
            "- **Ranking:** PAM-compatible first → fewer mismatches → fewer seed mismatches → higher similarity.\n"
            "- This is a transparent heuristic, **not** a validated cutting probability (not CFD/MIT).")
