Project Overview
GeneWeaver is a bioinformatics project focused on accelerating CRISPR sequence alignment using GPU computing. The objective is to improve genomic sequence analysis performance through parallel processing techniques.

# GeneWeaver: GPU-Accelerated CRISPR Alignment Engine

## 1. Project Overview

GeneWeaver is a Python tool that helps scientists check CRISPR guides before using them. It takes a DNA sequence and a guide RNA, finds where the guide matches, and shows which matches are risky. It can use an NVIDIA GPU to run faster and shows its results in a Streamlit web dashboard.

## 2. CRISPR Background

DNA is the instruction book of a living thing, written with four letters: A, C, G and T. CRISPR with the Cas9 enzyme is a gene-editing technology that works like molecular scissors. It cuts DNA at a chosen place so a gene can be fixed, removed or changed. It is used in medical research, for example on genetic diseases, and in agriculture.

## 3. How Cas9 Chooses a Cutting Site

Cas9 is directed by a **guide RNA**, a short sequence of about 20 letters. The enzyme moves to the place in the DNA that matches the guide and cuts there.

Two conditions decide where it can cut:
- **Guide match:** the DNA must match the guide. A perfect match is the intended target.
- **PAM:** a short pattern must sit next to the site. For SpCas9 the PAM is NGG, where N is any letter. Without a PAM, Cas9 does not cut.

## 4. The Problem

A guide can also match other places in the genome that are not exactly the same, with a few wrong letters called **mismatches**. Cas9 may cut at these places by mistake. They are called **off-targets**, and an off-target cut can damage a healthy gene.

Before an experiment, scientists need to know where a guide will cut and how many risky off-target sites exist. Genomes contain millions or billions of letters, so checking every site with mismatches is very slow on a CPU, which compares one site after another.

## 5. Why a GPU

Each comparison between the guide and a site is independent of the others. A CPU does a few comparisons at a time, while a GPU has thousands of small cores and runs thousands together. GeneWeaver uses this to do the same search faster.

Two libraries with almost the same interface make this possible:
- **NumPy** runs on the CPU.
- **CuPy** runs on an NVIDIA GPU.

The backend selection chooses CuPy when a CUDA GPU is found. If none is found, it falls back to NumPy and runs in CPU-only mode. The same code works on both.

## 6. System Design

```
  FASTA file (sequence + guides)
            |
            v
  1. Loader ............. reads the FASTA file
            |
            v
  2. Validation ......... checks for valid letters, cleans input
            |
            v
  3. Preprocessing ...... converts A, C, G, T into numbers
            |
            v
  4. PAM detection ...... finds NGG sites (candidate positions)
            |
            v
  5. Search engine ...... compares guide to each candidate,
            |             counts mismatches   [CPU or GPU backend]
            v
  6. Alignment + scoring  similarity score, off-target score
            |
            v
  7. Dashboard + reports  Streamlit pages, history, export
```

**Design decisions**
- **PAM detection comes first.** Only PAM sites can be cut, so most of the genome is skipped.
- **Validation comes early.** Bad input is stopped before it can break later steps.
- **One backend switch.** The same code runs on CPU and GPU, so the CPU result can be used to check the GPU result.
- **Separate modules.** The loader, PAM detector, aligner, scoring and backend are separate files, so each one can be tested on its own.

## 7. Main Components

| Component | Function |
|---|---|
| Loader and validator | Reads FASTA files and rejects or cleans invalid sequences |
| Preprocessing | Encodes sequences into numbers for fast comparison |
| PAM detector | Finds valid PAM sites |
| Aligner | Needleman-Wunsch (global) and Smith-Waterman (local) alignment |
| Mismatch search | Finds sites that match the guide with a limited number of mismatches |
| Scoring | Candidate similarity score and off-target score |
| Backend selection | Chooses CuPy (GPU) or NumPy (CPU) |
| Streamlit dashboard | Pages for analysis, results, off-targets, performance, history and reports |
| Database | Stores earlier analyses so they can be viewed again |
| Tests | Unit tests for each part |

## 8. Key Terms

| Term | Meaning |
|---|---|
| Genome | The complete DNA sequence of an organism |
| Guide RNA | The 20-letter sequence that directs Cas9 |
| PAM | The pattern next to the target that Cas9 needs (NGG) |
| Mismatch | A position where the guide and DNA letters differ |
| Off-target | A close, unintended match that could be cut by mistake |
| FASTA | A text format for sequences, with a header line starting with `>` followed by the sequence |
| Alignment | Lining up two sequences to measure how similar they are |
| Needleman-Wunsch | Global alignment: compares whole sequences end to end |
| Smith-Waterman | Local alignment: finds the best matching part inside a sequence |
| CUDA | NVIDIA's technology for running programs on its GPUs |

## 9. Dashboard Pages

- **Overview:** summary statistics, engine status and the latest run
- **Sequence Analysis:** input of sequences and guides, and running the pipeline
- **Alignment Results:** alignment output and scores
- **Off-Target Analysis:** risky near-matches with mismatch counts
- **GPU Performance:** CPU and GPU timing comparison
- **Analysis History:** earlier runs
- **Reports:** exported results

## 10. Limitations

- Results are computational predictions and are not validated by lab experiments.
- GPU mode needs an NVIDIA GPU with CUDA. Without one, the app runs in CPU-only mode.
- The current model covers the SpCas9 enzyme with the NGG PAM.

## 11. Future Work

- CPU vs GPU benchmark on larger genomes
- Support for other Cas enzymes and PAM patterns
- Off-target scoring that uses mismatch position
- More export formats and a fuller final report

## Author

Sayali Gade · Infotact Solutions, Python Development Internship
