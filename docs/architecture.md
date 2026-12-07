# Architecture
```
Streamlit UI (frontend/*) ──> backend.pipeline.run_analysis
   upload/paste ─> sequence_loader (Biopython) ─> sequence_validator ─> preprocessing (encode, revcomp)
   ─> scanner.create_scanner ──┬─ GPUScanner (Numba CUDA, device-resident reference)
                               └─ CPUScanner (NumPy)         [automatic fallback + runtime-error fallback]
   ─> off_target_detector (hits, PAM, scoring, ranking) ─> alignment_engine (NW + SW)
   ─> database (SQLite) ─> report_generator (CSV / JSON / PDF)
benchmark.py: seeded synthetic references, warm-up + repeats, identical inputs, output equality check
```
**GPU strategy (Stage 2):** the sandbox used to build this project had no NVIDIA GPU, so the CUDA path was
verified for *logic* with Numba's CUDA simulator (tests/test_gpu.py) and is exercised for real on any
machine with CUDA. Hardware detection (`detect_gpu`) never raises and never reports the simulator as a GPU.
Engine data flow: reference uploaded once → per guide: small guide/PAM tables up, one uint8 per window back.
This is *not* zero-copy and is not claimed to be.
