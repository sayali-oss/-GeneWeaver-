# User guide
See README §1–2. Input rules: FASTA (.fasta/.fa/.fna) or raw sequence; guides 17–25 nt, A/C/G/T/U only; references may contain N
(IUPAC ambiguity codes are converted to N with a warning). RNA U is converted to T. Max 6 mismatches, ≤ 50 guides, ≤ 50 Mbp total.
Engines: Auto (GPU if available), CPU only, GPU only (falls back to CPU with a visible message if the GPU fails).
