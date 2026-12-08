"""Central configuration for GeneWeaver.

Everything tunable lives here: CRISPR systems (PAM patterns), alignment scoring,
limits, and file locations.  Adding a new CRISPR system = adding one entry to
CRISPR_SYSTEMS (no other code change needed).
"""
from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
REPORTS_DIR = BASE_DIR / "reports"
DB_PATH = Path(os.environ.get("GENEWEAVER_DB", BASE_DIR / "geneweaver.db"))

APP_NAME = "GeneWeaver"
APP_SUBTITLE = "GPU-Accelerated CRISPR Alignment Engine"
APP_VERSION = "1.0.0"

# --------------------------------------------------------------------------- #
# Limits
# --------------------------------------------------------------------------- #
MAX_REFERENCE_BP = 50_000_000      # total bp accepted per analysis (sanity limit)
MIN_GUIDE_LEN = 17
MAX_GUIDE_LEN = 25
MAX_GUIDES = 50
MAX_MISMATCHES_LIMIT = 6           # UI/validator upper bound
MAX_CANDIDATES_PER_GUIDE = 5000    # hits kept per (guide, reference); truncation is reported
MAX_ALIGNMENTS_PER_GUIDE = 200     # detailed alignments computed for the top-ranked hits
ALIGNMENT_FLANK = 3                # extra nt on each side of the protospacer for Smith-Waterman

# --------------------------------------------------------------------------- #
# Alignment scoring (linear gap penalty)
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class AlignmentScheme:
    match: int = 2
    mismatch: int = -3
    gap: int = -5


DEFAULT_SCHEME = AlignmentScheme()

# --------------------------------------------------------------------------- #
# CRISPR systems
# --------------------------------------------------------------------------- #
@dataclass(frozen=True)
class CrisprSystem:
    key: str
    name: str
    pam: str            # IUPAC pattern, written 5'->3' on the strand that carries the protospacer
    pam_side: str       # "3prime" (PAM follows the protospacer) or "5prime" (PAM precedes it)
    default_guide_len: int
    seed_len: int       # PAM-proximal "seed" length used by the scoring heuristic (approximate)
    note: str = ""


CRISPR_SYSTEMS = {
    "SpCas9": CrisprSystem("SpCas9", "SpCas9 (S. pyogenes)", "NGG", "3prime", 20, 12,
                           "Canonical NGG PAM, 20-nt spacer, PAM 3' of the protospacer."),
    "SaCas9": CrisprSystem("SaCas9", "SaCas9 (S. aureus)", "NNGRRT", "3prime", 21, 10,
                           "NNGRRT PAM, ~21-nt spacer."),
    "Cas12a": CrisprSystem("Cas12a", "Cas12a / Cpf1 (AsCas12a)", "TTTV", "5prime", 23, 6,
                           "TTTV PAM located 5' of the protospacer."),
}
DEFAULT_SYSTEM = "SpCas9"

IUPAC = {
    "A": "A", "C": "C", "G": "G", "T": "T",
    "R": "AG", "Y": "CT", "S": "GC", "W": "AT", "K": "GT", "M": "AC",
    "B": "CGT", "D": "AGT", "H": "ACT", "V": "ACG", "N": "ACGT",
}

# --------------------------------------------------------------------------- #
# Benchmark defaults
# --------------------------------------------------------------------------- #
BENCH_SIZES_BP = [100_000, 500_000, 1_000_000, 5_000_000]
BENCH_REPEATS = 5
BENCH_SEED = 20261110          # reproducible synthetic benchmark sequences

DISCLAIMER = (
    "All off-target results are COMPUTATIONAL CANDIDATE PREDICTIONS based on sequence similarity "
    "and PAM compatibility. Scores are transparent heuristics, not validated biological "
    "probabilities, and must be confirmed experimentally."
)
