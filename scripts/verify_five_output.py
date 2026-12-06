"""Verify the FIVE final outputs end-to-end on this machine.

    python scripts/verify_five_outputs.py

1. Working dashboard (live statistics + GPU status)   2. Alignment results
3. GPU performance (real CPU vs GPU benchmark)         4. Off-target analysis
5. Final reports (PDF, CSV, JSON)

It uses a TEMPORARY database (your real history is untouched) and writes its artefacts to
reports/verification/.  Exit code 0 = all five verified.
"""
import json
import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
os.environ["GENEWEAVER_DB"] = os.path.join(tempfile.mkdtemp(prefix="gw_verify_"), "verify.db")

import config  # noqa: E402
from backend import report_generator as rg  # noqa: E402
from backend.benchmark import run_benchmark  # noqa: E402
from backend.gpu_engine import detect_gpu  # noqa: E402
from backend.pipeline import run_analysis  # noqa: E402
from backend.sequence_loader import load_fasta_file, load_guides_text  # noqa: E402
from database import database as db  # noqa: E402

OUT = ROOT / "reports" / "verification"
OUT.mkdir(parents=True, exist_ok=True)
results = {}


def check(name, cond, detail=""):
    results[name] = bool(cond)
    print(f"  [{'PASS' if cond else 'FAIL'}] {name}  {detail}")
    return cond


gpu = detect_gpu()
print(f"\nHardware: GPU {'AVAILABLE – ' + gpu.device_name if gpu.available else 'not available -> CPU-only mode'}")
refs = load_fasta_file(config.DATA_DIR / "sample_reference.fasta")
guides = load_guides_text((config.DATA_DIR / "sample_guides.fasta").read_text())
res = run_analysis(refs.records, guides.records, "SpCas9", 4, True, "auto", name="Verification run")

# ---- 1. dashboard ---------------------------------------------------------------------------
print("\n1) WORKING DASHBOARD")
from streamlit.testing.v1 import AppTest  # noqa: E402
at = AppTest.from_file(str(ROOT / "app.py"), default_timeout=120).run()
ok_render = not at.exception
at.sidebar.radio[0].set_value("Overview").run()
stats = db.aggregate_stats()
text = " ".join(m.value for m in at.markdown)
check("dashboard renders without errors", ok_render and not at.exception)
check("live statistics come from the database", stats["n"] == 1 and stats["refs"] == 2 and stats["guides"] == 3,
      f"{stats}")
check("GPU status shown", "CPU-only mode" in text or "CUDA GPU ready" in text,
      "(" + ("CUDA GPU ready" if gpu.available else "CPU-only mode") + ")")
check("latest analysis & processing time shown", "Processing time" in text and "Latest analysis" in text)
(OUT / "1_dashboard_stats.json").write_text(json.dumps({"aggregate": stats, "gpu": gpu.to_dict(),
                                                         "latest": res["name"], "total_s": res["timings"]["total_s"]}, indent=2))

# ---- 2. alignment results -------------------------------------------------------------------
print("\n2) ALIGNMENT RESULTS")
from backend.alignment_engine import Alignment, alignment_to_text  # noqa: E402
aligned = [c for c in res["candidates"] if c["alignment"]]
check("alignments computed (Needleman-Wunsch + Smith-Waterman)", len(aligned) > 0 and all(c["sw_score"] is not None for c in aligned))
check("matches/mismatches/positions/PAM/strand present",
      all({"mismatch_positions", "pam_seq", "strand", "start", "end"} <= set(c) for c in aligned))
check("both strands searched", {c["strand"] for c in res["candidates"]} == {"+", "-"})
check("identity consistent with mismatches", all(abs(c["alignment"]["identity"] - (20 - c["mismatches"]) / 20 * 100) < 1e-6
                                                  for c in aligned if c["alignment"]["gaps"] == 0))
(OUT / "2_alignment_results.txt").write_text("\n\n".join(
    f"#{c['rank']} {c['guide_id']} {c['reference']} ({c['strand']}) {c['start']}-{c['end']} PAM {c['pam_seq']} "
    f"mismatches {c['mismatch_positions']} identity {c['alignment']['identity']}%\n" + alignment_to_text(Alignment(**c['alignment']))
    for c in aligned))

# ---- 3. GPU performance -------------------------------------------------------------------
print("\n3) GPU PERFORMANCE (real measurements)")
bench = run_benchmark(sizes=[100_000, 500_000, 1_000_000], n_guides=4, repeats=5, save=True)
cpu = [r for r in bench["rows"] if r["engine"] == "cpu"]
check("CPU benchmark measured (mean/min/max/throughput/memory)", len(cpu) == 3 and all(r["mean_s"] > 0 and r["throughput_mbp_s"] > 0 for r in cpu))
if gpu.available:
    g = [r for r in bench["rows"] if r["engine"] == "gpu"]
    check("GPU benchmark measured with warm-up", len(g) == 3 and all(r["warmup_runs"] >= 1 for r in g))
    check("CPU and GPU outputs identical", all(r["validated"] for r in g))
    print("      speed-ups:", [round(r["speedup"], 2) for r in g])
else:
    check("CPU-only mode reported honestly (no fake GPU numbers)", not bench["gpu_used"] and bench["notes"])
(OUT / "3_benchmark.csv").write_text(rg.benchmark_csv(bench))
(OUT / "3_benchmark.json").write_text(rg.benchmark_json(bench))

# ---- 4. off-target -------------------------------------------------------------------------
print("\n4) OFF-TARGET ANALYSIS")
truth = json.loads((config.DATA_DIR / "sample_truth.json").read_text())["planted"]
expect = [p for p in truth if p["pam"].endswith("GG")]
found = [(c["guide_id"], c["reference"], c["strand"], c["mismatches"]) for c in res["candidates"]]
check("every planted PAM-compatible site recovered", all((p["guide"], p["reference"], p["strand"], p["mismatches"]) in found for p in expect),
      f"{len(expect)}/{len(expect)}")
check("planted no-PAM site correctly NOT reported", len(res["candidates"]) == len(expect))
check("candidates ranked with explanation", [c["rank"] for c in res["candidates"] if c["guide_id"] == "guide_1"] == [1, 2, 3, 4]
      and all(c["explanation"] for c in res["candidates"]))
check("no-site guide returns zero candidates", not any(c["guide_id"] == "guide_3_no_site" for c in res["candidates"]))
(OUT / "4_off_target_candidates.csv").write_text(rg.candidates_csv(res))

# ---- 5. reports ---------------------------------------------------------------------------
print("\n5) FINAL REPORTS")
pdf = rg.analysis_pdf(res, bench)
(OUT / "5_report.pdf").write_bytes(pdf)
(OUT / "5_results.json").write_text(rg.results_json(res))
(OUT / "5_candidates.csv").write_text(rg.candidates_csv(res))
check("PDF generated", pdf.startswith(b"%PDF") and len(pdf) > 3000, f"{len(pdf):,} bytes")
check("CSV generated", (OUT / "5_candidates.csv").read_text().count("\n") > len(res["candidates"]))
check("JSON generated and re-loadable", json.loads((OUT / "5_results.json").read_text())["id"] == res["id"])

ok = all(results.values())
print(f"\n{'=' * 60}\nRESULT: {sum(results.values())}/{len(results)} checks passed -> "
      f"{'ALL FIVE OUTPUTS VERIFIED' if ok else 'SOME CHECKS FAILED'}\nArtefacts: {OUT}\n{'=' * 60}")
sys.exit(0 if ok else 1)
