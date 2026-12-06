"""End-to-end UI test of all 7 dashboard pages using Streamlit's AppTest."""
from pathlib import Path

from streamlit.testing.v1 import AppTest

APP = str(Path(__file__).resolve().parents[1] / "app.py")

PAGES = ["Overview", "Sequence Analysis", "Alignment Results", "Off-Target Analysis",
         "GPU Performance", "Analysis History", "Reports"]


def _no_errors(at):
    assert not at.exception, [e.value for e in at.exception]
    assert not at.error, [e.value for e in at.error]


def test_full_workflow():
    at = AppTest.from_file(APP, default_timeout=120).run()
    _no_errors(at)
    # Overview -> run the sample analysis
    at.button[0].click().run(); _no_errors(at)
    assert any("Latest analysis" in m.value for m in at.markdown)
    # every page renders without an exception
    for p in PAGES:
        at.sidebar.radio[0].set_value(p).run()
        _no_errors(at)
    # Sequence Analysis: sample checkbox + Run
    at.sidebar.radio[0].set_value("Sequence Analysis").run()
    at.checkbox[0].check().run(); _no_errors(at)
    run_btn = [b for b in at.button if "RUN ANALYSIS" in b.label][0]
    assert not run_btn.disabled
    run_btn.click().run(); _no_errors(at)
    assert any("Analysis complete" in s.value for s in at.success)
    # Alignment page shows an alignment block
    at.sidebar.radio[0].set_value("Alignment Results").run(); _no_errors(at)
    assert any("aln-block" in m.value for m in at.markdown)
    # Performance: run a tiny benchmark
    at.sidebar.radio[0].set_value("GPU Performance").run(); _no_errors(at)
    at.multiselect[0].set_value([100_000]).run()
    [b for b in at.button if "benchmark" in b.label][0].click().run(); _no_errors(at)
    assert any("Benchmark finished" in s.value for s in at.success)
    at.sidebar.radio[0].set_value("Reports").run(); _no_errors(at)
    at.sidebar.radio[0].set_value("Analysis History").run(); _no_errors(at)


def test_run_button_disabled_without_input():
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.sidebar.radio[0].set_value("Sequence Analysis").run()
    assert [b for b in at.button if "RUN ANALYSIS" in b.label][0].disabled


def test_invalid_input_shows_errors():
    at = AppTest.from_file(APP, default_timeout=60).run()
    at.sidebar.radio[0].set_value("Sequence Analysis").run()
    at.text_area(key="ref_paste").set_value(">x\nACGTXXQ").run()
    at.text_area(key="guide_paste").set_value("ACGT").run()
    assert len(at.error) >= 2
