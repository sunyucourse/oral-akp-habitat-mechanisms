# Habitat-dependent Anna Karenina assembly in the human oral microbiome is driven by species turnover and variable selection and resisted by local biofilms

**Authors:** Xi Fu (Guangdong Pharmaceutical University), Yu Sun (South China Agricultural University)

**Version:** 1.0.0 · **Funding:** National Natural Science Foundation of China (NSFC) Key Program 42530702

Reproducible code and frozen statistical inputs for the dual-layer oral Anna
Karenina Principle (AKP) study: **32 public cohorts · 16 countries · 14
diseases · 35 clinical contrast cells · N = 2,865 unique persons**
(Layer 1: 16S amplicon, genus level, 19 cohorts / 27 contrast cells / 1,447
persons; Layer 2: shotgun metagenomics, species level, 13 cohorts / 8
contrast cells / 1,418 persons).

Main line of evidence: habitat-conditioned dispersion shifts (AKP), paired
within-host habitat validation, a pure-turnover / variable-selection dual
engine behind the local fluid AKP signal, and local biofilm resistance.

## Repository layout

```
README.md                 this file
LICENSE                   MIT (code) + CC-BY-4.0 (data tables and figures)
CITATION.cff              citation metadata
.zenodo.json              Zenodo deposit metadata
environment.yml           conda environment (Python 3.11, pinned)
requirements.txt          pip environment (same pins)
data/
  cohort_metadata_32.csv  the verified 32-cohort table (accessions, tiers,
                          habitats, phenotypes, case/control arms, DOI/PMID)
  DATA_SOURCES.md         per-cohort accession and download notes
  frozen_stats/           frozen statistical input tables (CSVs, full
                          precision; see "Frozen compute settings" below)
scripts/
  akp_reml.py             REML + modified Hartung-Knapp machinery (shared)
  akp_style.py            figure style + width-enforced vector export
  01_permanova_permdisp.py
  02_two_stage_reml_metareg.py
  03_paired_within_host_did.py
  04_null_baselga_dominance.py
  05_shapley_mediation_resistance.py
  06_make_figures.py
outputs/
  SHA256SUMS.txt          checksums of every shipped file
  figures/                the four main figures (PDF + 300 DPI PNG)
  S11b_Overall_REML.csv, S48_Shapley_Mediation.csv   key result tables
```

## Installation

```bash
conda env create -f environment.yml && conda activate oral-akp-habitat
# or, with pip:
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
```

Only NumPy, pandas, SciPy, matplotlib and PyMuPDF are required. The whole
pipeline is implemented in Python; no R installation is needed.

## Reproducing all tables and figures

Run from the repository root, in order. Scripts read `./data` and write
`./outputs`; each script validates its output against the frozen reference
tables and prints PASS/FAIL for every check.

```bash
python scripts/01_permanova_permdisp.py            # validate 35-cell dual-metric table
python scripts/02_two_stage_reml_metareg.py        # stratified + joint + S11b REML, meta-regression
python scripts/03_paired_within_host_did.py        # five paired-cohort DiD + RA recompute
python scripts/04_null_baselga_dominance.py        # mechanism meta layer (M1/M2/M3 pools + omnibus)
python scripts/05_shapley_mediation_resistance.py  # Shapley LMG, mediation, resistance
python scripts/06_make_figures.py                  # Figures 1-4 -> outputs/figures/
```

## Validation anchors (must hold after any re-run)

- S11b overall REML (Bray–Curtis): All 35 contrasts — pooled R = 1.0387,
  Wald 95% CI [1.0136, 1.0645], P = 0.0024; modified HK CI [1.0105, 1.0677],
  P = 0.0088; I² = 79.2%; R > 1 in 26/35 cells. Non-local-biofilm 26 —
  R = 1.0567, Wald [1.0322, 1.0818], P < 0.0001; HK [1.0290, 1.0852],
  P = 0.0003; I² = 52.8%; R > 1 in 23/26 cells.
- Joint local × fluid pool (main+extension): R = 1.0589, K = 12 cohorts.
- 16S habitat omnibus meta-regression (21 main cells, Bray–Curtis):
  Q_M = 11.038 (df = 2), P = 0.0040, R²_meta = 65.2%; disease class
  P = 0.6058.
- RA–China paired Bray–Curtis DiD: β = +0.06872 (95% CI 0.0327–0.1047).
- Dual-engine mediation of the local fluid–biofilm AKP gap: 75.0%
  (n = 23; OLS coefficient reduction, dual engines jointly).
- Shapley (LMG) engine shares: local n = 23 — turnover 64.0% / variable
  selection 35.1% / dominance release 0.9%; all 35 — 71.7% / 21.1% / 7.2%.
- Pure turnover vs AKP log R: local n = 23, r = +0.71, R² = 50.9%,
  P = 1.3e-04; all 35, r = +0.58.
- Local biofilm resistance vs local fluid: paired Bray–Curtis 130.4%,
  variable selection 92.6%, core-lock release 85.9%, richness 67.6%,
  pure turnover 64.3%, dominance release 40.5%.

## Frozen compute settings

Per-cell PERMANOVA/PERMDISP and the mechanism null models were computed from
the public per-sample abundance tables (`data/DATA_SOURCES.md`) with:
`nboot = 2000`, `nperm = 9999`, `seed = 20261204`, Lingoes correction,
spatial median, `sqrt(n/(n-1))` bias correction, log-normal Wald 95% CI on
log R, conservative modified Hartung–Knapp interval, and REML pooling
(two-stage cohort-nested for stratified 16S pools; 16S origin-nested stage 1
+ shotgun cells for joint pools; within-cohort fixed effect + cross-cohort
REML for the S11b overall pools). Those Monte Carlo results ship as frozen
input tables; the scripts above deterministically reproduce every pooled
value, regression, figure and validation from them. No raw per-subject data
are redistributed.

## Data availability and citation

All 32 cohorts are public; accessions and download notes are in
`data/DATA_SOURCES.md`. If you use this package, please cite the manuscript
and the archived release (see `CITATION.cff`; the Zenodo DOI is added to the
archived record upon release).

## License

- **Code** (`scripts/`): MIT License (see `LICENSE`).
- **Data tables and figures** (`data/`, `outputs/`): Creative Commons
  Attribution 4.0 International (CC-BY-4.0,
  https://creativecommons.org/licenses/by/4.0/).
