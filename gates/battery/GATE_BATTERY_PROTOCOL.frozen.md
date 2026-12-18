# Confirmatory protocol: few-failure adaptation with unit-valid conformal intervals for battery RUL

Status: FROZEN. This file was written and its SHA-256 recorded (`gates/battery/PROTOCOL_FREEZE.txt`) before
either confirmatory cohort was downloaded. Any later change is a labelled amendment at the end of this file,
with the reason and the time; the frozen text above the amendments is never edited.

Target journal: Machine Learning with Applications (backup: Results in Engineering).

## 0. Status of earlier work

Everything run on the Severson et al. (2019) cohort so far (gates G1/G2, the headroom pilot, gates H1/H2) is
**exploratory**. It chose the method and the scope (batteries), so none of it counts as evidence here. The
Severson cells appear below only as a *source* pool for one shift; no Severson cell is ever a confirmatory
target.

## 1. Question

When an operating condition, a cell chemistry or a test laboratory changes, and only k cells at the new
setting have run to end of life, can a model adapted on those k cells give remaining-useful-life (RUL)
intervals that (a) keep cell-level coverage near 90%, (b) are clearly narrower than recalibrating the
unadapted model on the same k cells, and (c) beat standard uncertainty methods on the interval score?

## 2. Data

| Cohort | Role | Cells | Chemistry | Licence | Integrity check |
|---|---|---|---|---|---|
| Zhu et al. 2022 (Zenodo 10.5281/zenodo.6405084) | confirmatory source and target | 130 (NCA, NCM, NCM+NCA) | NCA, NCM, blend | CC BY 4.0 | MD5 published on Zenodo |
| Ma et al. 2022 (Mendeley Data 10.17632/nsc7hnsg4s.2) | confirmatory target | 77 | LFP/graphite | CC BY 4.0 | SHA-256 published on Mendeley |
| Severson et al. 2019 (already held) | source only | 124 used before | LFP/graphite | CC BY 4.0 | SHA-256 recorded earlier |

All files are checked against the published checksums; our own SHA-256 of every file goes in
`data_raw/SHA256SUMS.txt`.

### 2.1 Per-cycle features (same five for every cohort)

For every cycle n of a cell, from the cohort's own records:

1. `qd` = discharge capacity / nominal capacity
2. `qc` = charge capacity / nominal capacity
3. `dq` = `qd` − `qd` of the cell's first kept cycle
4. `ce` = discharge capacity / charge capacity (set to 1 if charge capacity is 0)
5. `tc` = charge duration of the cycle (time with positive current; Severson: the summary `chargetime`)

Nominal capacity: Severson and Ma 1.1 Ah; Zhu NCA and NCM 3.5 Ah, Zhu NCM+NCA 2.5 Ah (values stated by the
data authors). Non-finite values become 0. Temperature and resistance are not used, because not every cohort
records them. The first cycle of each cell is dropped (formation and setup effects), as before.

Features are standardised per side of each shift (source side, target side), using the unlabelled rows of
that side only (no RUL labels), as in the exploratory gates.

### 2.2 End of life and RUL

End of life (EOL) is the first cycle at which the 5-cycle centred rolling median of `qd` falls below 0.80.
Severson keeps its own `cycle_life` field (exploratory amendment A1 of GATE_G1_G2), which follows the same
80%-of-nominal rule. RUL at cycle n = EOL − n. Rows after EOL are dropped. A cell that never reaches EOL, or
has fewer than 20 kept cycles (the window length), is excluded and listed in
`data_cache/battery_conf_exclusions.txt`.

### 2.3 Conditions

- Zhu: one condition per (chemistry, temperature, charge/discharge rate) as encoded in the file name
  `CY<temp>-<charge>_<discharge>-#<tag>`.
- Ma: one condition (all 77 cells share the charge protocol and temperature; the shift is laboratory and
  protocol).
- Severson: one pooled source condition (all three batches).

## 3. Shifts (folds), fixed by rule

A target condition is eligible if it has **at least 22 cells** that pass 2.2 (16 labelled + at least 6 for
evaluation). A source pool is eligible if it has at least 20 such cells.

- **Type T (operating-condition shift, same chemistry, Zhu).** For each chemistry in {NCA, NCM} and each
  eligible condition t of it: source = all other conditions of the same chemistry, target = t.
- **Type C (chemistry shift, Zhu).** For each eligible NCM condition t: source = all NCA cells, target = t.
  For each eligible NCA condition t: source = all NCM cells, target = t.
- **Type L (laboratory and protocol shift).** Source = all Severson cells, target = all Ma cells.

The NCM+NCA blend cells (a different cell type and nominal capacity) are never a target and are not used in any source pool
either, so every source pool is a single chemistry. If a fold's source pool fails the 20-cell rule it is
dropped and listed. The fold list is printed and saved before any model is trained.

Target chemistry groups, used in C2: NCA (Zhu NCA targets), NCM (Zhu NCM targets), LFP (Ma).

**Minimum design.** If fewer than 3 folds in total, or no eligible fold in one of the three target chemistry
groups, the confirmatory test is declared NOT RUNNABLE for that group and this is reported as such; the
gates in section 6 are then evaluated only where they are defined and the missing group counts as a fail
for C2.

## 4. Protocol per fold and seed

Seeds 0, 1, 2, 3, 4. k ∈ {10, 16} labelled target cells. α = 0.10.

1. Source: random 80% of source cells train the source model, 20% are the source calibration cells
   (rng 1000+seed).
2. Target: random permutation of target cells (rng 2000+seed). Labelled cells = first k. Evaluation cells =
   positions 16 onwards, the same for both k, so k = 10 and k = 16 are scored on identical cells.
3. Model: the exploratory 1D-CNN with 3 quantile heads (0.05, 0.5, 0.95), window 20, stride 5, 30 epochs,
   Adam lr 1e-3, batch 256 (exploratory battery settings, not re-tuned). Fine-tuning: Adam lr 3e-4, batch 128,
   20 epochs (H1/H2 settings). Gaussian-head variants (B5, B6) use the same trunk with a (mean, log-variance)
   head trained by Gaussian negative log-likelihood, same epochs and learning rates.
4. Every method below gets the same source cells, the same k labelled target cells and is scored on the same
   evaluation cells. No method sees evaluation labels. No hyperparameter is chosen on the confirmatory cohorts.

### 4.1 Methods

Proposed:

- **P: XFT-HJ+** — leave-one-cell-out fine-tuning on the k labelled cells (k fine-tuned copies of the source
  model, each leaving out one cell), out-of-fold nonconformity scores per held-out cell, and the hierarchical
  (cell-level) jackknife+ interval (Lee, Barber & Willett 2023): each held-out cell's scores carry weight
  1/((k+1)·m_i), plus mass 1/(k+1) at infinity. Point prediction = mean of the k fine-tuned medians.

Baselines (9):

- **B1 QR-src** — source model's raw 5%–95% quantiles, no calibration.
- **B2 CQR-src** — split conformalised quantile regression (Romano et al. 2019) calibrated on the source
  calibration cells.
- **B3 WCQR-src** — weighted split conformal for covariate shift (Tibshirani et al. 2019): CQR scores on the
  source calibration cells, weighted by a domain classifier's odds (logistic regression on each window's
  per-feature mean and last value, source-calibration windows vs unlabelled target windows), weights clipped
  to [0.01, 100], with the usual test-point mass.
- **B4 CQR-recal** — CQR of the unadapted source model calibrated on the k labelled target cells.
- **B5 DE-ft** — deep ensemble (Lakshminarayanan et al. 2017) of 5 Gaussian-head models trained on source with
  different seeds, each fine-tuned on all k labelled cells; mixture mean ± 1.645 × mixture standard deviation.
- **B6 MCD-ft** — Monte Carlo dropout (Gal & Ghahramani 2016): Gaussian-head model with dropout 0.1 before the
  last two linear layers, trained on source, fine-tuned on all k labelled cells, 50 stochastic passes; mean ±
  1.645 × total standard deviation (spread of the means plus mean predicted variance).
- **B7 QR-ft** — source model fine-tuned on all k labelled cells, raw quantiles.
- **B8 CQR-ft-split** — fine-tune on the first ⌈k/2⌉ labelled cells, CQR calibration on the rest.
- **B9 CQR-tgt** — target only: model trained from scratch (same settings) on the first ⌈k/2⌉ labelled cells,
  CQR calibration on the rest.

Ablation (reported, not part of the gates):

- **A1 XFT-pooled** — P's fine-tuned copies and scores, but one pooled split-conformal quantile over all
  out-of-fold scores (no cell-level weighting).

### 4.2 Metrics (all reported for every method)

Per evaluation cell, then averaged over cells (cell-weighted; window-pooled values also reported):

- PICP (coverage of the 90% interval), MPIW (mean width, cycles),
- interval score / Winkler score at α = 0.10: (u − l) + (2/α)(l − y)·1[y < l] + (2/α)(y − u)·1[y > u],
- RMSE and MAE of the point prediction (median head; mean for B5/B6; mean of fine-tuned medians for P and A1),
- number of infinite intervals (must be 0 for k ≥ 10 by construction; any infinite width makes that method's
  MPIW and interval score infinite for that block).

A *block* is one (fold, seed, k). Intervals are not clipped at zero.

## 5. Statistics

- **Friedman test** over all 10 methods (P + B1–B9) on block-level interval score; mean ranks reported.
- **Wilcoxon signed-rank**, one-sided (P lower), on the block-level log ratio log(IS_P / IS_B) for each of the
  9 baselines, exact null distribution, Holm correction over the 9 comparisons, family α = 0.05.
- **Fold-level robustness check**: per fold, average log ratio over seeds and k; count folds where P beats each
  baseline (reported).
- **95% confidence intervals**: percentile bootstrap (10 000 resamples, resampling folds, then blocks within
  folds) for mean PICP, the MPIW ratio P/B4, and the mean log interval-score ratio vs each baseline.
- Implementations are written in numpy (exact Wilcoxon by dynamic programming over rank sums; chi-square tail
  by the regularised incomplete gamma function) and checked against known values in the self-test.

## 6. Confirmatory gates (all must pass)

- **C1 Validity.** P's cell-weighted PICP averaged over all blocks ≥ 0.88, and every fold's mean (over seeds
  and k) ≥ 0.80.
- **C2 Efficiency.** MPIW ratio P / B4 (CQR-recal), computed as mean MPIW of P over mean MPIW of B4 per
  target chemistry group, ≤ 0.85 overall (all blocks) and ≤ 0.85 in at least 2 of the 3 groups
  (NCA, NCM, LFP), and ≤ 1.00 in every group.
- **C3 Superiority.** Friedman p < 0.05, P has the best (lowest) mean Friedman rank, and all 9 Holm-corrected
  Wilcoxon tests reject at 0.05.
- **C4 Point accuracy.** P's RMSE averaged over blocks ≤ B4's RMSE (the unadapted model's median), and P's
  RMSE ≤ 1.10 × the best RMSE among B5–B9.

Verdict: CONFIRMED if C1–C4 all pass; otherwise NOT CONFIRMED, with each gate's numbers reported as they are.
The verdict wording is never changed after the run.

## 7. Run discipline

- The gate script is written and self-tested on synthetic data and on the exploratory Severson cohort only.
  It runs on the confirmatory cohorts **once**, end to end; the run log, per-block CSV and verdict JSON are
  kept unedited.
- Parsing amendments: if a confirmatory file cannot be parsed as described in 2.1–2.3, the parser may be
  fixed before the run. Each fix is logged as an amendment with the reason. Parsing may read EOL labels to
  apply 2.2 and 3 (counting eligible cells); no model is trained or scored on confirmatory data before the
  single run.
- If the run crashes, it resumes from the last completed block with unchanged code, or, if code must change
  to fix the crash, the fix is an amendment and completed blocks are kept.
- No names, account names or local paths in code, logs or outputs.

## Amendments

(none)
