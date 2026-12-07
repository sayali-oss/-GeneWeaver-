# Testing
`python -m pytest -q` → 54 tests (real-GPU test skips automatically without CUDA).
Covers: valid/invalid/empty FASTA, invalid characters, exact / 1-mismatch / multi-mismatch, forward & reverse strand, PAM present/missing,
multiple and zero sites, GPU available/unavailable, CPU fallback (incl. mid-run GPU failure), 2 Mbp workload, report generation,
SQLite history, planted-site recovery, and an end-to-end Streamlit AppTest of all 7 pages.
GPU kernel logic is verified against the CPU engine in Numba's CUDA simulator for all three CRISPR systems.
`python scripts/verify_five_outputs.py` runs the five-output acceptance check.
