"""PAGE 2 - Sequence analysis (input, configuration, run)."""
import pandas as pd
import streamlit as st

import config
from backend.gpu_engine import detect_gpu
from backend.pipeline import AnalysisConfigError, run_analysis
from backend.sequence_loader import LoadResult, load_fasta_file, load_fasta_text, load_guides_text
from frontend import ui


def _merge(*results: LoadResult) -> LoadResult:
    out = LoadResult()
    for r in results:
        out.records += r.records
        out.errors += r.errors
        out.warnings += r.warnings
    return out


def _seq_table(records):
    rows = []
    for r in records:
        c = r.info
        rows.append({"ID": r.id, "Length (bp)": c["length"], "GC %": c["gc_percent"],
                     "A": c["counts"]["A"], "C": c["counts"]["C"], "G": c["counts"]["G"],
                     "T": c["counts"]["T"], "N": c["counts"]["N"],
                     "Preprocessing": "; ".join(r.log) or "none needed"})
    return pd.DataFrame(rows)


def render():
    ui.header("Sequence Analysis", "Load sequences, configure the CRISPR search and run the engine")
    gpu = detect_gpu()

    col_a, col_b = st.columns(2)
    with col_a:
        st.subheader("1 · Reference DNA")
        use_sample = st.checkbox("Use bundled synthetic sample reference + guides", value=False,
                                 help="Two synthetic sequences with planted CRISPR sites (see docs).")
        ups = st.file_uploader("Upload FASTA (.fasta, .fa, .fna)", type=["fasta", "fa", "fna", "fas", "txt"],
                               accept_multiple_files=True, key="ref_up")
        pasted = st.text_area("…or paste DNA / FASTA", height=110, key="ref_paste",
                              placeholder=">my_sequence\nACGT… (a bare sequence is also accepted)")
    with col_b:
        st.subheader("2 · Guide RNA")
        gup = st.file_uploader("Upload guides (FASTA or one per line)", type=["fasta", "fa", "txt"], key="guide_up")
        gpaste = st.text_area("…or enter guide(s), one per line (DNA or RNA, optional name first)", height=110,
                              key="guide_paste", placeholder="guide_A GACGCAUAAAGAUGAGACGC\nGAGTCCGAGCAGAAGAAGAA")

    # ---- load + validate -------------------------------------------------------------------
    refs, guides = LoadResult(), LoadResult()
    parts_r, parts_g = [], []
    if use_sample:
        parts_r.append(load_fasta_file(config.DATA_DIR / "sample_reference.fasta"))
        parts_g.append(load_guides_text((config.DATA_DIR / "sample_guides.fasta").read_text()))
    for f in ups or []:
        parts_r.append(load_fasta_text(f.getvalue(), "reference", default_id=f.name.rsplit(".", 1)[0]))
    if pasted.strip():
        parts_r.append(load_fasta_text(pasted, "reference", default_id="pasted_sequence"))
    if gup is not None:
        parts_g.append(load_guides_text(gup.getvalue()))
    if gpaste.strip():
        parts_g.append(load_guides_text(gpaste))
    refs, guides = _merge(*parts_r), _merge(*parts_g)

    st.subheader("3 · Validation")
    v1, v2 = st.columns(2)
    with v1:
        for e in refs.errors: st.error(e)
        for w in refs.warnings: st.warning(w)
        if refs.records:
            st.success(f"{len(refs.records)} reference sequence(s) loaded – {sum(len(r.sequence) for r in refs.records):,} bp")
            ui.table(_seq_table(refs.records))
        elif not refs.errors:
            st.info("No reference loaded yet.")
    with v2:
        for e in guides.errors: st.error(e)
        for w in guides.warnings: st.warning(w)
        if guides.records:
            st.success(f"{len(guides.records)} guide(s) valid")
            ui.table(_seq_table(guides.records)[["ID", "Length (bp)", "GC %", "A", "C", "G", "T"]])
        elif not guides.errors:
            st.info("No guide loaded yet.")

    st.subheader("4 · Configuration")
    c1, c2, c3, c4 = st.columns(4)
    sys_key = c1.selectbox("CRISPR system", list(config.CRISPR_SYSTEMS),
                           format_func=lambda k: f"{config.CRISPR_SYSTEMS[k].name} – PAM {config.CRISPR_SYSTEMS[k].pam}")
    max_mm = c2.slider("Max mismatches", 0, config.MAX_MISMATCHES_LIMIT, 4)
    req_pam = c3.checkbox("Require PAM", value=True, help="Untick to also list non-PAM sites (flagged).")
    engines = ["Auto (GPU if available)", "CPU only"] + (["GPU only"] if gpu.available else [])
    eng = c4.selectbox("Compute engine", engines)
    st.caption(f"System note: {config.CRISPR_SYSTEMS[sys_key].note}  ·  GPU: "
               + (f"{gpu.device_name}" if gpu.available else f"unavailable – {gpu.reason}"))
    name = st.text_input("Analysis name (optional)", "")

    mode = {"Auto (GPU if available)": "auto", "CPU only": "cpu", "GPU only": "gpu"}[eng]
    ready = bool(refs.records and guides.records and not refs.errors and not guides.errors)
    if st.button("▶ RUN ANALYSIS", type="primary", disabled=not ready):
        bar = st.progress(0.0, text="Starting…")
        try:
            res = run_analysis(refs.records, guides.records, sys_key, max_mm, req_pam, mode, name,
                               progress=lambda f, m: bar.progress(f, text=m))
            st.session_state["current"] = res
            bar.empty()
            s = res["summary"]
            st.success(f"Analysis complete in {res['timings']['total_s']:.3f} s on {res['engine']['used'].upper()} – "
                       f"{s['perfect_targets']} perfect-match target(s), {s['off_targets']} off-target candidate(s).")
            if res["engine"]["fallback_reason"] and mode != "cpu":
                st.warning(res["engine"]["fallback_reason"])
            if not res.get("saved"):
                st.warning("Result could not be saved to history: " + res.get("save_error", "unknown error"))
            st.info("Open **Alignment Results**, **Off-Target Analysis** or **Reports** in the sidebar.")
        except AnalysisConfigError as exc:
            bar.empty(); st.error(f"Invalid configuration: {exc}")
        except Exception as exc:  # noqa: BLE001 - keep the app alive
            bar.empty(); st.error(f"Analysis failed: {type(exc).__name__}: {exc}")
    if not ready:
        st.caption("Provide at least one valid reference and one valid guide to enable the Run button.")
