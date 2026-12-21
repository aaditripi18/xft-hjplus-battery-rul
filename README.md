# XFT-HJ+: failure-triggered transfer learning with cell-level conformal intervals for battery RUL

Code, frozen protocol and result files for the manuscript *Failure-triggered transfer learning with cell-level
conformal intervals for battery remaining-useful-life prediction under temperature, chemistry and laboratory shifts*.

A battery model trained under one operating condition, chemistry or laboratory loses accuracy and calibration when
it is moved to a new one. XFT-HJ+ uses the first few cells that fail under the new condition twice:

1. **Cross-fitted fine-tuning.** For each failed cell *c_i*, the source model is fine-tuned on the other *k − 1*
   failed cells (leave-one-cell-out), giving *k* fine-tuned quantile models.
2. **Cell-level jackknife+.** Each fine-tuned model scores the one cell it did not see. Every cell gets total weight
   1/(*k* + 1), however many windows it has, and the weighted (1 − α) quantile of these out-of-fold scores gives the
   prediction interval for a new cell in service.

Under exchangeability of cells, the interval covers the RUL of a new cell's window with probability at least
1 − 2α (Proposition 1). Intervals are finite only when *k* ≥ ⌈1/α⌉ − 1, i.e. *k* ≥ 9 at α = 0.10 (Corollary 1).

## Confirmatory result (frozen protocol, single run)

Four shifts (temperature, two chemistry shifts, one laboratory shift) × 5 seeds × *k* ∈ {10, 16} = 40 blocks,
compared with nine baselines and one ablation.

| Gate | Criterion | Result |
|---|---|---|
| C1 coverage | mean PICP ≥ 0.88, every shift ≥ 0.80 | **pass**: 0.946 mean, 0.938 worst shift |
| C2 efficiency | width ≤ 0.85 × CQR-recal overall and in 2 of 3 chemistries, ≤ 1.00 in all | **pass**: 0.41 × overall |
| C3 superiority | Friedman p < 0.05, best mean rank, all nine Holm-corrected Wilcoxon tests reject at 0.05 | **fail**: not significant against the fine-tuned quantile regressor (p = 0.132) |
| C4 accuracy | RMSE ≤ unadapted model and ≤ 1.10 × best fine-tuned baseline | **pass**: 83.9 vs 272.4 cycles unadapted |

Verdict: **not confirmed** (C3 failed), reported as pre-registered in `results/battery_conf_verdict.json`.

## Repository layout

```
gates/GATE_BATTERY_PROTOCOL.md          confirmatory protocol (hypotheses, metrics, baselines, tests, gates)
gates/battery/GATE_BATTERY_PROTOCOL.frozen.md   copy of the protocol as frozen
gates/battery/PROTOCOL_FREEZE.txt       freeze time, protocol SHA-256 and pre-run hashes of code, features and folds
gates/battery/features_conf.py          per-cycle features for the three cohorts
gates/battery/gate_conf.py              confirmatory runner: selftest, folds, run, verdict
gates/battery/explore_ext.py            exploratory extension (k = 3, 5; per-chemistry; runtime and memory)
gates/battery/safe_pickle.py            allow-list unpickler for the Ma et al. files
gates/g1g2/, gates/h1h2/                model and conformal modules reused by gate_conf.py, with their earlier
                                        pre-registered pilot protocols (gates/GATE_G1_G2.md, gates/GATE_H1_H2.md)
paper/make_tables.py                    Tables 2–6 from the result files
paper/make_figures.py                   Figures 1–4 (300 dpi PNG and vector PDF)
results/                                per-block results, verdict, fold list, timing, saved predictions
data_raw/SHA256SUMS.txt                 checksums of every downloaded data file
```

## Setup

Python 3.12 on CPU is enough (no GPU needed).

```bash
python -m venv .venv
source .venv/bin/activate            # Windows: .venv\Scripts\activate
pip install torch --index-url https://download.pytorch.org/whl/cpu
pip install -r requirements.txt
```

or `conda env create -f environment.yml`. The reported runs used PyTorch 2.15.0 (CPU build) with 8 threads; any
recent 2.x release runs the code.

## Data

The three cohorts are public under CC BY 4.0 and are not redistributed here. Download them into `data_raw/` as
described in [`data_raw/README.md`](data_raw/README.md), then check them:

```bash
cd data_raw && sha256sum -c SHA256SUMS.txt --ignore-missing && cd ..
```

| Cohort | Chemistry | Cells used | Role | Source |
|---|---|---|---|---|
| Severson et al. (2019) | LFP/graphite | 128 | source (laboratory shift) | [data.matr.io](https://data.matr.io/1/projects/5c48dd2bc625d700019f3204) |
| Zhu et al. (2022) | NCA, NCM | 97 | source and target (temperature and chemistry shifts) | [Zenodo 10.5281/zenodo.6405084](https://doi.org/10.5281/zenodo.6405084) |
| Ma et al. (2022) | LFP/graphite | 77 | target (laboratory shift) | [Mendeley Data 10.17632/nsc7hnsg4s.2](https://doi.org/10.17632/nsc7hnsg4s.2) |

This is Table 1 of the manuscript. Cells that never reached end of life in the released files, or had fewer than 20
usable cycles, are excluded by the frozen rule (45 cells); the list is written to `data_cache/battery_conf_exclusions.txt`.

## Reproducing the results

Run every command from the repository root. `-I` keeps Python from importing anything from the working directory.

```bash
# 1. features for all three cohorts -> data_cache/battery_conf.npz
python -I gates/battery/features_conf.py all

# 2. confirmatory run (frozen protocol)
python -I gates/battery/gate_conf.py selftest    # synthetic data and statistics checks
python -I gates/battery/gate_conf.py folds       # fold list; must match results/battery_conf_folds.json
python -I gates/battery/gate_conf.py run         # 40 blocks, resumable; about 20 min on an 8-core CPU
python -I gates/battery/gate_conf.py verdict     # -> results/battery_conf_verdict.json

# 3. exploratory extension (not pre-registered)
python -I gates/battery/explore_ext.py           # about 30 min; -> results/explore_*.csv|json|npz

# 4. tables and figures from the result files
python -I paper/make_tables.py                   # -> results/tables/table2.md ... table6.md
python -I paper/make_figures.py                  # -> paper/figures/fig1..fig4 (.png, .pdf)
```

Steps 1–3 need the raw data. Step 4 needs only the files already in `results/`, so the tables and figures can be
regenerated straight after cloning.

To check that the code and fold list are the ones recorded before the confirmatory run:

```bash
grep -E '^[0-9a-f]{64} \*(gates|results)/' gates/battery/PROTOCOL_FREEZE.txt | sha256sum -c
```

After step 1, the rebuilt feature file can be checked the same way (it is byte-identical to the frozen one):

```bash
grep -E '^[0-9a-f]{64} \*data_cache/' gates/battery/PROTOCOL_FREEZE.txt | sha256sum -c
```

## Tables and figures

| Manuscript item | Content | Script | Input |
|---|---|---|---|
| Table 1 | Cohorts | (dataset facts, above) | `features_conf.py` exclusion log |
| Table 2 | Per-shift confirmatory results | `paper/make_tables.py` | `battery_conf_runs.csv`, `battery_conf_folds.json` |
| Table 3 | All methods, 40 blocks, Friedman ranks, Holm p | `paper/make_tables.py` | `battery_conf_runs.csv`, `battery_conf_verdict.json` |
| Table 4 | Sample efficiency, *k* ∈ {3, 5, 10, 16} | `paper/make_tables.py` | `explore_runs.csv` |
| Table 5 | Per-chemistry results | `paper/make_tables.py` | `explore_runs.csv` |
| Table 6 | CPU runtime and memory | `paper/make_tables.py` | `explore_timing.csv`, `explore_env.json` |
| Fig. 1 | Method pipeline | `paper/make_figures.py` | none |
| Fig. 2 | Coverage against normalised width | `paper/make_figures.py` | `battery_conf_runs.csv` |
| Fig. 3 | *k* sweep and per-chemistry coverage | `paper/make_figures.py` | `explore_runs.csv` |
| Fig. 4 | RUL interval trajectories | `paper/make_figures.py` | `explore_preds_*.npz` |

## Licence

Code and result files: MIT (see `LICENSE`). The datasets keep their own CC BY 4.0 licences; cite the original
publications when you use them.
