import csv
import io
import json

from backend import report_generator as rg
from backend.benchmark import run_benchmark
from backend.pipeline import run_analysis
from database import database as db


def _res(sample, save=False):
    refs, guides, _ = sample
    return run_analysis(refs.records, guides.records, "SpCas9", 4, True, "cpu", name="t", save=save)


def test_csv_json_pdf_reports(sample):
    res = _res(sample)
    rows = list(csv.DictReader(io.StringIO(rg.candidates_csv(res))))
    assert len(rows) == res["summary"]["total_candidates"] > 0
    assert json.loads(rg.results_json(res))["summary"] == res["summary"]
    bench = run_benchmark(sizes=[20_000], n_guides=1, repeats=3, save=False)
    pdf = rg.analysis_pdf(res, bench)
    assert pdf.startswith(b"%PDF") and len(pdf) > 3000
    assert "size_bp" in rg.benchmark_csv(bench) and json.loads(rg.benchmark_json(bench))["rows"]


def test_pdf_with_no_candidates():
    from backend.sequence_loader import load_fasta_text, load_guides_text
    res = run_analysis(load_fasta_text(">r\n" + "ACAC" * 30).records,
                       load_guides_text("g GACGCATAAAGATGAGACGC").records, "SpCas9", 2, True, "cpu", save=False)
    assert rg.analysis_pdf(res).startswith(b"%PDF")


def test_history_roundtrip_and_filters(sample, tmp_path):
    p = tmp_path / "h.db"
    res = _res(sample)
    db.save_analysis(res, p)
    assert db.get_analysis(res["id"], p)["summary"] == res["summary"]
    assert len(db.list_analyses(path=p)) == 1
    assert db.list_analyses(search="synthetic_chrA", path=p) and not db.list_analyses(search="zzz", path=p)
    assert not db.list_analyses(engine="gpu", path=p)
    assert db.aggregate_stats(p)["n"] == 1 and db.latest_analysis(p)["id"] == res["id"]
    db.delete_analysis(res["id"], p)
    assert db.get_analysis(res["id"], p) is None


def test_large_workload():
    from backend.benchmark import make_random_codes
    from backend.preprocessing import PreparedReference, decode
    import time
    from backend.sequence_loader import load_guides_text
    n = 2_000_000
    fwd, rev = make_random_codes(n, 9)
    seq = decode(fwd)
    from backend.sequence_loader import SeqRecordLite
    rec = SeqRecordLite("big", "", seq, seq, [], [], {"length": n, "counts": {}, "gc_percent": 0})
    t = time.perf_counter()
    res = run_analysis([rec], load_guides_text("g GACGCATAAAGATGAGACGC").records, "SpCas9", 5, True, "cpu", save=False)
    assert res["timings"]["windows_scanned"] == 2 * (n - 22) and time.perf_counter() - t < 60
