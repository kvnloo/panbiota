# PANBIOTA (`panbiota`)

**Unified zero-tuning computational biology ecosystem and canonical workflow layer across all 16 OpenEvidence methods** — from raw sequencing reads, de novo genomes, isoform transcriptomes, variants, gene prediction, remote protein homology, and phylogenetics through single-cell RNA-seq, ATAC-seq, and spatial transcriptomics.

[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
[![Python 3.10+](https://img.shields.io/badge/python-3.10+-blue.svg)](pyproject.toml)

![PANBIOTA Ecosystem Overview](https://raw.githubusercontent.com/openevidence/panbiota/main/figures/fig1_panbiota_ecosystem.png)

---

## Why PANBIOTA?

Each package in the stack is independently installable on PyPI and requires **no dataset-specific tuning** (zero resolution sliders, perplexity knobs, or sequencing-platform flags). **PANBIOTA** provides the lightweight, strictly lazy-imported glue layer uniting all 16 methods behind:

1. **One Canonical `AnnData` Contract & Provenance Ledger (`pb.schema`):**
   - Standardizes `.layers["counts"]`, `.layers["panbiota_clean"]`, `.obsm["X_panbiota"]`, `.obsm["X_meridian"]`, `.obs["panbiota_cluster"]`, `.obs["panbiota_pseudotime"]`, `.obs["panbiota_doublet_prob"]`, `.obs["panbiota_spatial_domain"]`, and an HDF5/h5ad-safe append-only provenance ledger in `.uns["panbiota"]["history"]`.
   - Every downstream single-cell wrapper automatically reads the canonical upstream contract (e.g., `pb.embed(adata)` and `pb.cluster(adata)` consume `X_panbiota`; `pb.de(adata)` defaults to Isocline's condition-orthogonal `within_donor_pca` on raw `.layers["counts"]`; `pb.da(adata)` uses `X_panbiota` and adds raw `.layers["counts"]` when `test_intrinsic=True`; `pb.run_scrna` forwards `donor` as `split_key` into `pb.grn`).
2. **One-Line End-to-End Pipelines:**
   - `pb.run_scrna(adata, batch_key=..., condition=..., donor=...)` chains `Meniscus -> MERIDIAN -> FISSURE -> Rheon` (+ `Fulcrum` & `Isocline` when `condition`/`formula` and `donor` are given, + `Nomos` when `tfs` or `run_grn=True` is supplied) in one call.
   - `pb.run_spatial(adata)` chains `SOLSTICE -> MERIDIAN` (with zero `scanpy` requirement).
   - `pb.run_atac(adata)` chains `INTAGLIO -> MERIDIAN -> FISSURE`.
   - `pb.run_genomics(...)` chains `VERNIER -> run_scrna`, `SCANSION -> PARALLAX -> CLADON`, `WEFT -> PARALLAX -> CLADON`, and `Carina -> SCANSION`.
3. **Zero Dependency Bloat & Fast Lazy Imports:**
   - Core `pip install panbiota` depends only on `anndata`, `numpy`, `scipy`, and `pandas` and imports in `< 0.15 s` (`~17–45 ms` measured with zero eager backend imports).
   - Calling a wrapper whose backend is not installed raises `MissingBackendError` with the exact `pip install` command.

---

## Installation

All 16 core methods and the optional Orrery observatory are published on PyPI:

```bash
# Minimal glue layer (lazy imports, CLI & provenance schema)
pip install panbiota

# Complete 16-method ecosystem + Orrery observatory
pip install "panbiota[all]"

# Domain-specific extras
pip install "panbiota[core-live]" # Core 8 methods (Meniscus, MERIDIAN, FISSURE, Rheon, Fulcrum, Nomos, SOLSTICE, PARALLAX)
pip install "panbiota[scrna]"     # Single-cell RNA-seq stack (7 methods)
pip install "panbiota[spatial]"   # Spatial transcriptomics (SOLSTICE + MERIDIAN)
pip install "panbiota[sc]"        # Full single-cell, spatial & ATAC stack (10 methods)
pip install "panbiota[genomics]"  # Read mapping, assembly, variants, annotation, homology & phylogeny (7 methods)
pip install "panbiota[trio]"      # One-click proband/duo/trio phased assembly & joint calling (CARINA + CHIASM)
pip install "panbiota[explore]"   # Optional Orrery billion-scale observatory
```

*Note: some genomics backends installed via `[genomics]` or `[all]` compile native C++20 extensions on platforms without prebuilt wheels and require `g++` or `clang++` (`panbiota doctor` reports any tool needing a C++ compiler).*

Inspect your environment at any time with:

```bash
panbiota doctor
```

---

## Quickstart

### 1. End-to-End Single-Cell RNA-seq (`AnnData`)

```python
import anndata as ad
import panbiota as pb

adata = ad.read_h5ad("pbmc_raw_counts.h5ad")

# Step-by-step with automatic canonical slot handoff:
pb.pp(adata, batch_key="batch")                          # Meniscus -> X_panbiota, panbiota_clean
pb.embed(adata)                                          # MERIDIAN -> X_meridian
pb.cluster(adata)                                        # FISSURE  -> panbiota_cluster
pb.traj(adata)                                           # Rheon    -> panbiota_pseudotime
pb.da(adata, condition="label", donor="replicate")       # Fulcrum  -> panbiota_da_lfc / fdr / sig
pb.de(adata, condition="label", donor="replicate")       # Isocline -> uns["panbiota_de"]
pb.grn(adata, tf_names=["STAT1", "IRF7", "SPI1"])        # Nomos    -> uns["nomos"]

# Or run the entire pipeline in one call:
pb.run_scrna(adata, batch_key="batch", condition="label", donor="replicate")

# Inspect append-only provenance ledger:
print(pb.schema.get_history(adata))
```

### 2. Spatial Transcriptomics & Peak-Free scATAC-seq

```python
# Spatial domains, SVGs, signaling & manifold embedding (SOLSTICE -> MERIDIAN)
pb.run_spatial(adata_visium, spatial_key="spatial")

# Peak-free scATAC embedding & clustering (INTAGLIO -> MERIDIAN -> FISSURE)
pb.run_atac(adata_atac)
```

### 3. Genomics & Sequence-to-Phylogeny Workflows

```python
# Raw single-cell FASTQs -> VERNIER -> full scRNA-seq stack
adata = pb.run_genomics(
    "fastq_to_scrna",
    fastq_paths=["sample_R1.fastq.gz", "sample_R2.fastq.gz"],
    fasta_path="genome.fa",
    gtf_path="genes.gtf",
)

# Genome FASTA -> SCANSION gene prediction -> PARALLAX homology search -> CLADON MSA & tree
res = pb.run_genomics(
    "genome_to_tree",
    genome_fasta="contigs.fa",
    protein_db="reference_proteins.faa",
    out_dir="results/genome_to_tree",
)
```

### 4. One-Click Proband / Trio (and experimental Duo) Phased Calling (`CARINA` + `CHIASM`)

```python
# Zero external binaries (no minimap2, samtools, hifiasm, yak, bgzip, or tabix)
res = pb.call_trio(  # or pb.trio_call(...)
    ref="reference.fa.gz",
    proband="child.hifi.fastq.gz",
    maternal="mother.hifi.fastq.gz",
    paternal="father.hifi.fastq.gz",
    out_vcf="trio_phased.vcf.gz",
)
print(res.mode, res.n_snp, res.n_indel, res.n_sv, res.n_denovo)
```

### 5. Command-Line Interface

```bash
panbiota doctor
panbiota run-scrna raw_counts.h5ad -o processed.h5ad --condition label --donor replicate
panbiota run-spatial visium.h5ad -o visium_processed.h5ad
panbiota trio-call --ref ref.fa --proband child.fq.gz --maternal mom.fq.gz --paternal dad.fq.gz -o trio.vcf.gz
panbiota info processed.h5ad
```

---

## Live End-to-End Performance (16-Thread CPU)

Measured end-to-end on real public datasets with zero subsampling and zero tuning knobs (16 CPU threads, 3 interleaved runs per step for Kang 2018 and DLPFC `pb.spatial`):

| Workflow & Dataset | Step / Package | 16-Thread CPU | Key Output |
| :--- | :--- | :---: | :--- |
| **Kang 2018 PBMC — `pb.pp`** | `meniscus-sc 0.8.0` | 134.9 s | Ambient-cleaned counts + `X_panbiota`, 0.0% 5-seed DA flips, 5,657 MiB peak RSS |
| **Kang 2018 PBMC — `pb.embed`** | `meridian-embed 0.12.0` | 9.9 s | 2D `X_meridian` (all 24,673 cells) |
| **Kang 2018 PBMC — `pb.cluster`** | `fissure-cluster 0.8.0` | 3.4 s | 10 clusters (zero resolution knob) |
| **Kang 2018 PBMC — `pb.da`** | `fulcrum-sc 0.9.0` | 4.4 s | 6,656 shifted cells, 27.0% shifted (8 paired donors, IFN-β vs ctrl) |
| **Kang 2018 PBMC — `pb.de`** | `isocline 0.3.3` (`within_donor_pca`) | 112.5 s | 537 DE genes (`IFI6`, `IFIT1`, `ISG15`, `CXCL10`, `IFIT3`, `MX1`) |
| **DLPFC 151673 Visium — `pb.spatial`** | `solstice-spatial 0.7.3` | 202.1 s | **6 domains**, ARI 0.571, **4,970 SVGs**, 0 Poisson null FPs, 1,852 MiB peak RSS |
| **DLPFC 151673 Visium — `pb.embed`** | `meridian-embed 0.12.0` | 6.1 s | 2D `X_meridian` on `X_solstice` (3,639 spots × 33,538 genes) |

---

## The 16-Method PANBIOTA Ecosystem

| Method | Package | PANBIOTA API | Domain | Role |
| :--- | :--- | :--- | :--- | :--- |
| **Meniscus** | `meniscus-sc>=0.8.0` | `pb.pp` | Single-cell | Ambient RNA, doublets, denoising & batch integration |
| **MERIDIAN** | `meridian-embed>=0.6.0` | `pb.embed` | Single-cell | Multi-scale 2D/3D manifold embedding & online transform |
| **FISSURE** | `fissure-cluster>=0.4.1` | `pb.cluster` | Single-cell | Hierarchical clustering & online label assignment |
| **Rheon** | `rheon-sc>=0.4.0` | `pb.traj` | Single-cell | Splicing-free manifold flow, pseudotime & fate |
| **Fulcrum** | `fulcrum-sc>=0.9.0` | `pb.da` | Single-cell | Cluster-free donor-aware differential abundance & state shifts |
| **Isocline** | `isocline>=0.3.3` | `pb.de`, `pb.de_bulk` | Single-cell / Bulk | Donor-aware continuous single-cell & bulk differential expression |
| **Nomos** | `nomos-grn>=2.0.0` | `pb.grn` | Single-cell | Causal gene regulatory networks & perturbation simulation |
| **SOLSTICE** | `solstice-spatial>=0.7.3` | `pb.spatial` | Spatial | Spatial domains, SVGs & cell-cell signaling |
| **INTAGLIO** | `intaglio-atac>=0.4.4` | `pb.atac` | Epigenomics | Peak-free scATAC embedding, TF footprinting & cis-linking |
| **VERNIER** | `vernier-sc>=0.2.0` | `pb.map` | Sequencing | Blind-chemistry single-cell short- & long-read mapper/quantifier |
| **Carina** | `carina-asm>=0.4.0` | `pb.assemble_genome`, `pb.call_trio` | Genomics | Haplotype-resolved de novo genome assembly |
| **WEFT** | `weft-asm>=0.2.0` | `pb.assemble_transcriptome` | Transcriptomics | De novo & reference-guided isoform transcriptome assembly |
| **CHIASM** | `chiasm>=1.6.1` | `pb.call_variants`, `pb.call_trio` | Genomics | Unified SNP, indel, mosaic & structural variant calling |
| **SCANSION** | `scansion>=1.0.0` | `pb.annotate` | Genomics | Zero-retrain eukaryotic & prokaryotic gene prediction |
| **PARALLAX** | `parallax-align>=0.10.2` | `pb.search` | Homology | Structure-aware translated DNA & protein remote homology search |
| **CLADON** | `cladon>=1.0.0` | `pb.align`, `pb.tree` | Phylogenetics | Structure-aware multiple sequence alignment & ML phylogeny |
| *Orrery (opt)* | `orrery-sc>=0.1.0` | `pb.explore` | Visualization | Interactive billion-scale `.h5ad` single-cell observatory |

---

## Upstream Known Issues by Workflow

PANBIOTA pins fixed minimum versions for resolved upstream issues (`meniscus-sc>=0.8.0`, `fulcrum-sc>=0.9.0`, `isocline>=0.3.3`, `nomos-grn>=2.0.0`, `solstice-spatial>=0.7.3`, `chiasm>=1.6.1`, `parallax-align>=0.10.2`, `intaglio-atac>=0.4.4`) and avoids known faulty paths by default (`pb.da` defaults `test_intrinsic=False`; `pb.grn` defaults `use_pseudotime=False`, uses soft `prior=`, and skips missing-value covariates; `pb.run_scrna` propagates Meniscus zero-structure abstention). Remaining measured and upstream caveats:

- **`pb.spatial` (SOLSTICE >= 0.7.3):** SVG calls vary modestly across seeds (2.75% of top-2,000 DLPFC genes flip across 5 seeds), and binary `0/1` matrices bypass the count model (314–317 of 320 false SVGs on a 40× depth-gradient null; pass raw integer or log-normalized counts) — [SOLSTICE Limitations](https://github.com/openevidence/solstice#limitations--tradeoffs).
- **`pb.run_scrna` / `pb.da` (Meniscus >= 0.8.0 + Fulcrum >= 0.9.0):** On real structured Kang control cells (12,315 × 15,706, 8 donors) split within donor with one arm thinned 3× (where cell types are present and DA runs rather than abstaining), `pb.da` calls 3,379 false DA cells (27.4%; 0 with no depth shift, and 0 false DE genes from Isocline 0.3.3) — [Fulcrum Known Issues](https://github.com/openevidence/fulcrum#known-issues-090).

- **`pb.grn` / `pb.run_scrna` (Nomos):** Mirror e-BH edge calls vary across seeds and cell orders, and depth nulls can leak at large scale — [Nomos Known Issues](https://github.com/openevidence/nomos#known-issues-213).
- **`pb.embed` (MERIDIAN):** Megascale streaming projection can pile points onto atlas atoms and curved unrolling can toggle across seeds — [MERIDIAN Known Issues](https://github.com/openevidence/meridian#honest-trade-offs-and-limitations).
- **`pb.cluster` (FISSURE):** Skewed non-Gaussian nulls can over-split above 65,536 cells and rare populations at <=0.5% can be missed — [FISSURE Limitations](https://github.com/openevidence/fissure#known-limitations-v080).
- **`pb.traj` (Rheon):** Unrooted orientation is heuristic and seeded trajectories vary across `random_state` — [Rheon Known Issues](https://github.com/openevidence/rheon#known-issues-090).
- **`pb.atac` / `pb.run_atac` (INTAGLIO):** Pass fragment-count matrices rather than 2x Tn5 insertion-count matrices, which inflate rank — [INTAGLIO Known Issues](https://github.com/openevidence/intaglio#known-issues-044).
- **`pb.call_trio` / `pb.assemble_genome` (Carina):** Experimental single-parent duo phasing can lose or duplicate sequence — [Carina Limitations](https://github.com/openevidence/carina#limitations).
- **`pb.annotate` / `pb.run_genomics` (SCANSION):** Do not pass hard-masked (`N`-masked) genome FASTAs (hard masking disables splicing and drops >95% of gene calls) — [SCANSION Known Issues](https://github.com/openevidence/scansion#known-issues-145).
- **`pb.align` / `pb.tree` / `pb.align_and_tree` (CLADON):** Tree topology shows column-order dependence and star-tree branch supports can be overconfident — [CLADON Known Issues](https://github.com/openevidence/cladon#known-issues).
- **`pb.assemble_transcriptome` (WEFT) & `pb.map` (VERNIER):** Hybrid multi-BAM order shifts ~1% of WEFT calls ([WEFT Limitations](https://github.com/openevidence/weft#limitations)); strict per-cell EM splits exact-copy retro-pseudogenes in VERNIER ([VERNIER Limitations](https://github.com/openevidence/vernier#limitations)).
- **`pb.segment` / `pb.run_spatial(transcripts_path=...)` (SEPTUM):** Optional raw-transcript wrapper (`pip install "panbiota[spatial-seg]"`, requires a C++20 compiler for `septum 0.3.1`; not recommended over vendor segmentation by default; supply nuclear priors whenever available) — [SEPTUM Known Limitations](https://github.com/openevidence/septum#known-limitations).
- **Companion tools registered in `panbiota doctor` (not auto-chained):** `SOLVUS` ([Limitations](https://github.com/openevidence/solvus#limitations)), `APSIDAL` ([Limitations](https://github.com/openevidence/apsidal#honest-limitations)), `LITTORAL` ([Known Issues](https://github.com/openevidence/littoral#known-issues-040)), and `CUPELLA` ([Known Issues](https://github.com/openevidence/cupella#known-issues-031)).
---

## License

MIT License — see [LICENSE](LICENSE). Copyright (c) 2026 Alexander Tarashansky, OpenEvidence.

## Known Issues

- Known issue (0.3.0): when you pass your own design to `pb.da`, or a formula to `pb.run_scrna`, the abundance test uses the first term of the formula, not `condition`. List the condition first (`~ condition + batch`) or pass `contrast="condition"` to `pb.da`. Conditions with three or more levels need an explicit contrast. Fixed on main.
