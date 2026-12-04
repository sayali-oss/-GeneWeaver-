"""PAGE 5 - GPU performance and CPU vs GPU benchmark."""
import pandas as pd
import plotly.express as px
import streamlit as st

import config
from backend.benchmark import run_benchmark
from backend.gpu_engine import detect_gpu
from database import database as db
from frontend import ui


def bench_df(b: dict) -> pd.DataFrame:
    df = pd.DataFrame(b["rows"])
    df["engine"] = df["engine"].str.upper()
    df["size"] = df["size_bp"].apply(lambda n: f"{n/1e6:g} Mbp" if n >= 1e6 else f"{n/1e3:g} kbp")
    return df


def render():
    ui.header("GPU Performance", "Real, measured CPU vs GPU benchmarks – nothing is simulated or hard-coded")
    gpu = detect_gpu()
    c = st.columns(4)
    with c[0]: ui.card("GPU availability", ui.badge("CUDA GPU ready" if gpu.available else "CPU-only mode", gpu.available))
    with c[1]: ui.card("Device", gpu.device_name if gpu.available else "—", f"compute capability {gpu.compute_capability}" if gpu.available else "")
    with c[2]: ui.card("GPU memory", f"{gpu.total_memory_mb:,.0f} MB" if gpu.available else "—",
                       f"{gpu.free_memory_mb:,.0f} MB free" if gpu.available else "")
    with c[3]: ui.card("Active engine", "GPU (Numba CUDA)" if gpu.available else "CPU (NumPy)", "auto mode")
    if not gpu.available:
        ui.note(f"<b>CPU-only mode.</b> {gpu.reason} The benchmark below measures the CPU engine only; "
                "GPU timings and speed-up are shown only on machines with an NVIDIA CUDA GPU.")

    st.subheader("Run benchmark")
    a, b, c3 = st.columns(3)
    sizes = a.multiselect("Reference sizes (bp)", config.BENCH_SIZES_BP + [10_000_000],
                          default=config.BENCH_SIZES_BP[:3], format_func=lambda n: f"{n:,}")
    n_guides = b.number_input("Guides per run", 1, 32, 4)
    repeats = c3.number_input("Repeated runs", 3, 20, config.BENCH_REPEATS)
    if st.button("▶ Run CPU vs GPU benchmark", type="primary", disabled=not sizes):
        bar = st.progress(0.0, text="Starting…")
        try:
            bench = run_benchmark(sorted(sizes), int(n_guides), int(repeats),
                                  progress=lambda f, m: bar.progress(f, text=m))
            st.session_state["bench"] = bench
            bar.empty()
            st.success("Benchmark finished and saved.")
        except Exception as exc:  # noqa: BLE001
            bar.empty(); st.error(f"Benchmark failed: {type(exc).__name__}: {exc}")

    bench = st.session_state.get("bench") or db.latest_benchmark()
    if not bench:
        st.info("No benchmark has been run yet.")
        return
    st.caption(f"Benchmark from {bench['timestamp']} · {bench['hardware']['platform']} · "
               f"{bench['hardware']['cpu_logical_cores']} logical cores")
    with st.expander("Method"):
        st.write(bench["method"])
    for n in bench.get("notes", []):
        (st.warning if "WARNING" in n or "failed" in n else st.info)(n)

    df = bench_df(bench)
    gp = df[df["engine"] == "GPU"]
    if len(gp):
        m = st.columns(3)
        with m[0]: ui.card("Best speed-up", f"{gp['speedup'].max():.1f}×", "mean time, CPU ÷ GPU")
        with m[1]: ui.card("Peak GPU throughput", f"{gp['throughput_mbp_s'].max():.0f} Mbp/s", "both strands")
        with m[2]: ui.card("Results identical", "yes" if gp["validated"].all() else "NO", "CPU vs GPU outputs")
    summary = df[["size", "engine", "n_guides", "repeats", "mean_s", "min_s", "max_s", "throughput_mbp_s",
                  "windows_per_s", "speedup", "peak_host_mem_mb", "gpu_mem_mb", "process_cpu_percent",
                  "gpu_util_percent", "validated"]].copy()
    ui.table(summary.round(4))

    order = [f"{n/1e6:g} Mbp" if n >= 1e6 else f"{n/1e3:g} kbp" for n in bench["sizes_bp"]]
    kw = dict(x="size", color="engine", barmode="group", category_orders={"size": order})
    g1, g2 = st.columns(2)
    with g1:
        fig = px.bar(df, y="mean_s", error_y=df["max_s"] - df["mean_s"], error_y_minus=df["mean_s"] - df["min_s"],
                     title="Execution time (mean, min–max bars)", **kw)
        fig.update_yaxes(title="seconds"); ui.plot(fig, key="p_time")
    with g2:
        fig = px.bar(df, y="throughput_mbp_s", title="Throughput", **kw)
        fig.update_yaxes(title="Mbp scanned / s"); ui.plot(fig, key="p_thr")
    g3, g4 = st.columns(2)
    with g3:
        fig = px.bar(df, y="peak_host_mem_mb", title="Peak host memory per scan (tracemalloc)", **kw)
        fig.update_yaxes(title="MB"); ui.plot(fig, key="p_mem")
    with g4:
        if len(gp):
            fig = px.line(gp, x="size", y="speedup", markers=True, title="GPU speed-up vs CPU",
                          category_orders={"size": order})
            fig.update_yaxes(title="× faster"); ui.plot(fig, key="p_speed")
        else:
            st.info("Speed-up chart appears when a CUDA GPU is available.")
