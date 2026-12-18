# Gates G1 and G2 — protocol (fixed 2026-12-15, before any model output)

The pass rules are copied unchanged from PHASE1_REPORT.md section 5. This file fixes every choice the
rules leave open. Anything changed after results are seen is added at the bottom as a dated,
labelled amendment; the original text stays.

## Pass rules (unchanged)
- **G1:** source-only split CQR has mean held-out-condition coverage ≤ 0.85 in at least 2 of 3
  domains, AND worst-condition coverage ≤ 0.80 in at least one domain.
- **G2:** in every domain that met G1's mean clause, the oracle has mean coverage in [0.88, 0.92]
  AND mean width ≤ 1.5 × the source-only mean width.
- G1 fail or G2 fail → topic rejected.

## Common settings
- Target coverage 1 − α = 0.90. Quantile model outputs τ = 0.05, 0.50, 0.95.
- CQR (Romano et al. 2019): score s = max(q̂_lo − y, y − q̂_hi); q = the ⌈(n+1)(1−α)⌉-th smallest
  calibration score (q = +∞ if that index exceeds n); interval [q̂_lo − q, q̂_hi + q].
- Model: 1D-CNN over a window of per-step feature vectors. Conv(32,k5)–ReLU–Conv(32,k5)–ReLU–
  Conv(32,k3)–ReLU–global average pool–Linear(64)–ReLU–Linear(3). Pinball loss summed over the three
  quantiles. Adam lr 1e-3, batch 256, fixed epochs per domain (below), no early stopping, CPU, 8 threads.
- Seeds 0, 1, 2. The seed sets weight init, batch order, the source train/calibration unit split
  and the oracle target split.
- Every split is by **unit** (engine, bearing, cell); windows of one unit never fall on two sides.
- **Source-only:** train on 80% of source units, calibrate on the other 20% (at least 2 units).
- **Oracle:** the same trained model; calibrate on labelled target units (the "oracle calibration"
  half); score on the other target units (the "evaluation" half). Source-only is scored on **the same
  evaluation units**, so both numbers come from identical test windows.
- Coverage = share of evaluation windows whose true y lies in the interval (pooled over windows).
  Width = mean interval width, in the domain's label units.
- Per domain: mean held-out coverage = mean over held-out conditions and seeds. Worst-condition
  coverage = min over held-out conditions of the seed-mean coverage. Width ratio = (mean oracle
  width) / (mean source-only width), both averaged over conditions and seeds.
- Inputs are standardised with statistics computed from **unlabelled** data only (label-free, so a
  deployed system could do the same).

## Domain 1 — turbofan (C-MAPSS)
- Units: training-file engines (run to failure, full labels). The official test files are not used.
- Label: RUL in cycles, capped at 125 (standard piecewise-linear target).
- Inputs: 14 sensors (drop sensors 1, 5, 6, 10, 16, 18, 19). Operating-condition normalisation:
  KMeans (k = 6, seed 0) on the 3 operating settings of all four subsets pooled; each sensor is
  z-scored per (subset, cluster) with that subset's own unlabelled rows.
- Window 30 cycles, stride 1; engines shorter than 30 cycles are dropped.
- **Dev shifts (held-out conditions) for G1/G2:** FD001→FD002, FD002→FD001, FD001→FD003.
  Reserved for G4, not touched now: FD003→FD004, FD004→FD003, FD002→FD004.
- Oracle split of target engines: 50% calibration / 50% evaluation.
- Epochs: 30.

## Domain 2 — bearings (XJTU-SY)
- Conditions: 35 Hz/12 kN, 37.5 Hz/11 kN, 40 Hz/10 kN, 5 bearings each.
- **Held-out conditions:** leave-one-condition-out, all three folds (there is no spare condition;
  G4 will use new seeds, and this is stated in the paper).
- Per minute file, per channel (horizontal, vertical): RMS, standard deviation, peak, crest factor,
  kurtosis, skewness, and log energy in 8 equal FFT bands of 0–12.8 kHz → 14 × 2 = 28 features.
- Normalisation: per bearing, z-score each feature with the mean and std of that bearing's first 10
  minutes (label-free healthy baseline).
- Label: normalised RUL y = (T − t)/T, t = minute index (1..T), T = number of files.
- Window 10 minutes, stride 1 (bearings with < 10 files keep windows starting at 1 with left padding
  by repetition of the first row).
- Source calibration: 2 of the 10 source bearings. Oracle: all 10 ways to choose 2 of the 5 target
  bearings for calibration, the other 3 for evaluation; per seed the 10 results are averaged.
- Epochs: 60.

## Domain 3 — batteries (Severson et al. 2019)
- Cells: the three batch files. Excluded before any modelling: cells whose summary capacity never
  falls to 0.88 Ah; batch 2017-05-12 cells 0–4 and batch 2017-06-30 cells 7, 8, 9, 15, 16 (the
  continued tests that span two batches). Cycle 1 dropped.
- **Held-out conditions:** leave-one-batch-out, three folds (batches differ in charging policies and
  test dates).
- Per cycle inputs from the summary: discharge capacity, internal resistance, mean and max
  temperature, charge time, and capacity change from cycle 2 → 6 features.
- Normalisation: z-score each feature with mean/std over all unlabelled cycles of the cells in the
  same fold side (source cells for source, target cells for target).
- Label: RUL in cycles = (first cycle with capacity ≤ 0.88 Ah) − current cycle; cycles after
  end of life dropped.
- Window 20 cycles, stride 5.
- Oracle split of target cells: 50% / 50%.
- Epochs: 30.

## Outputs
- `results/g1_g2_runs.csv`: one row per domain × held-out condition × seed × method
  (source_only, oracle) with coverage, width, n_eval_windows, n_eval_units.
- `results/g1_g2_verdict.json`: the per-domain aggregates and the G1/G2 verdicts computed by the rule
  above, nothing else.
- Self-test first on synthetic data where the true shift is known (coverage must drop under a shift
  and recover with oracle calibration); the real run starts only if the self-test passes.

## Amendments

**A1 (2026-12-15, before any model was trained or any coverage computed; data handling only).**
The battery rule "end of life = first cycle with capacity ≤ 0.88 Ah" removed every cell in batches
2017-05-12 and 2018-04-12: those tests stop at about 0.8805 Ah, one cycle before crossing 0.88, and
the dataset's own `cycle_life` field (equal to the last recorded cycle + 1) marks end of life.
Changed to: end of life = the dataset's `cycle_life` field (as in Severson et al. 2019); cells with a
missing `cycle_life` are dropped; RUL = cycle_life − cycle; cycles after cycle_life are dropped. The
continued-test exclusions are unchanged. Pass rules unchanged.

**A2 (2026-12-15, after the synthetic self-test, before any real-data model was trained; reporting
only, pass rules unchanged).** On synthetic data with *no* shift, source-only CQR averaged 0.858
(SD 0.035, 9 runs) instead of 0.90, while the oracle averaged 0.897. The likely reason: windows
from one unit are correlated and only ~20% of source units calibrate, so window-pooled coverage
can fall below nominal even without shift. Part of any G1 drop could therefore be clustering rather
than operating-condition shift. Added, per domain, a **no-shift control**: all units of the domain
pooled, random unit split 2/3 "source" / 1/3 "target" (seed-specific), same pipeline, seeds 0–2.
Its source-only coverage is reported next to the G1 numbers as the no-shift reference. It is
not part of the pass rule. Self-test acceptance (not a gate) set to: no shift → source-only mean in
[0.84, 0.94] and oracle in [0.87, 0.93]; shift → source-only < 0.80 and oracle in [0.87, 0.93],
each averaged over 3 synthetic data sets × 3 seeds.

## Result (2026-12-15) — G1 PASS, G2 FAIL → topic rejected under the fixed rule

Source: `results/g1_g2_runs.csv`, `results/g1_g2_verdict.json` (9 runs per domain, all complete).

| Domain | Source-only mean cov | Worst held-out | No-shift control (source-only) | Oracle mean cov | Width ratio oracle/source-only | G1 mean | G2 |
|---|---|---|---|---|---|---|---|
| Turbofan | 0.755 | 0.647 (FD001→FD003) | 0.910 | 0.904 | 1.67 | yes | **fail** (width) |
| Bearings | 0.837 | 0.720 (40 Hz/10 kN) | 0.864 | 0.846 | 1.17 | yes | **fail** (coverage) |
| Batteries | 0.472 | 0.215 (2018-04-12) | 0.849 | 0.881 | 2.84 | yes | **fail** (width) |

- G1: all three domains ≤ 0.85 mean; worst ≤ 0.80 in all three → **PASS**.
- G2: no domain meets both clauses → **FAIL**. Per the pre-registered rule the topic is rejected.
- Diagnostics (not part of the rule): FD002→FD001 shows no drop (0.923). Bearings' drop (0.837) is
  close to their own no-shift control (0.864), so most of the bearing gap is clustering/small samples,
  not condition shift; even labelled target calibration covers only 0.846 there. Oracle width relative
  to the no-shift control width: turbofan 1.76×, bearings 1.17×, batteries 2.82×.
