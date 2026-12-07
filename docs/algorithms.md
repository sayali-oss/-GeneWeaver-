# Algorithms
**Scan.** For window start *i* on strand *s*: mismatches = #{k : s[i+spacer_off+k] ≠ guide[k]} (N always mismatches);
PAM ok = every PAM position satisfies its IUPAC set (N never satisfies). Window = guide + PAM; 3' PAM systems:
spacer_off=0, pam_off=L; 5' PAM systems: pam_off=0, spacer_off=len(PAM). Reverse strand = same scan on the reverse
complement; position *j* on it maps to forward [n-j-w, n-j).
**Alignment.** Linear gap scoring (match +2, mismatch −3, gap −5). Needleman-Wunsch: full DP + traceback (diag>up>left).
Smith-Waterman: DP floored at 0, traceback from the first maximal cell, run on protospacer ± 3 nt flank.
**Scoring (heuristic, not a probability).** weight = 2.0 for the PAM-proximal seed (SpCas9 12 nt, SaCas9 10, Cas12a 6 – approximate,
configurable), else 1.0. similarity = 100·(1 − Σ w(mismatched) / Σ w(all)).
Rank: PAM-compatible → fewer mismatches → fewer seed mismatches → higher similarity → position. Ranking is per guide across references.
**Datasets.** `data/sample_*.fasta` are synthetic (numpy seed 7) with 7 planted sites listed in `sample_truth.json`
(one deliberately lacks an NGG PAM). Benchmarks use seeded random sequences. Limitation: not real genomes.
**Tolerance.** CPU/GPU outputs are integer mismatch counts → required to be exactly equal.
