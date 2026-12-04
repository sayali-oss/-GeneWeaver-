"""PAGE 7 - Reports and exports."""
import streamlit as st

from backend import report_generator as rg
from database import database as db
from frontend import ui


def render():
    ui.header("Reports", "Download CSV, JSON and PDF reports generated from your real results")
    res = ui.get_current()
    if not res:
        st.info("No analysis available yet – run one first.")
        return
    bench = st.session_state.get("bench") or db.latest_benchmark()
    st.caption(f"Report for: **{res['name']}** ({res['timestamp']})")
    tag = res["id"]

    c = st.columns(3)
    c[0].download_button("⬇ Candidates CSV", rg.candidates_csv(res), f"geneweaver_{tag}_candidates.csv", "text/csv")
    c[1].download_button("⬇ Full results JSON", rg.results_json(res), f"geneweaver_{tag}_results.json", "application/json")
    try:
        pdf = rg.analysis_pdf(res, bench)
        c[2].download_button("⬇ PDF report", pdf, f"geneweaver_{tag}_report.pdf", "application/pdf", type="primary")
    except Exception as exc:  # noqa: BLE001
        c[2].error(f"PDF generation failed: {exc}")

    st.subheader("Benchmark export")
    if bench:
        b = st.columns(2)
        b[0].download_button("⬇ Benchmark CSV", rg.benchmark_csv(bench), "geneweaver_benchmark.csv", "text/csv")
        b[1].download_button("⬇ Benchmark JSON", rg.benchmark_json(bench), "geneweaver_benchmark.json", "application/json")
    else:
        st.info("Run a benchmark on the GPU Performance page to enable benchmark export.")

    st.subheader("Report preview")
    s = res["summary"]
    st.markdown(f"**{res['name']}** · {res['config']['system']} (PAM {res['config']['pam']}) · "
                f"engine **{res['engine']['used'].upper()}**  \n"
                f"{s['n_references']} reference(s), {s['total_bp']:,} bp · {s['n_guides']} guide(s) · "
                f"**{s['perfect_targets']}** perfect-match · **{s['off_targets']}** off-target candidates")
    ui.table(ui.candidates_df(res).head(25))
    with st.expander("CSV preview"):
        st.code("\n".join(rg.candidates_csv(res).splitlines()[:12]), language="csv")
    ui.disclaimer()
