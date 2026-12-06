import os
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
# every test session uses a throw-away database, never the user's real history
os.environ["GENEWEAVER_DB"] = os.path.join(tempfile.mkdtemp(prefix="gw_test_"), "test.db")

import pytest  # noqa: E402


@pytest.fixture(scope="session")
def sample():
    from backend.sequence_loader import load_fasta_file, load_guides_text
    import json
    refs = load_fasta_file(ROOT / "data/sample_reference.fasta")
    guides = load_guides_text((ROOT / "data/sample_guides.fasta").read_text())
    truth = json.loads((ROOT / "data/sample_truth.json").read_text())
    return refs, guides, truth
