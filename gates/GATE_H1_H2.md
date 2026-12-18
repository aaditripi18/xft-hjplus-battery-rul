# Gates H1 / H2 — protocol (frozen 2026-12-15, before any H1/H2 run)

Topic: few-failure adaptation with unit-valid conformal intervals (PHASE1_REPORT.md section 10).
Code: `gates/h1h2/gate_h1h2.py`. Outputs: `results/h1_h2_runs.csv`, `results/h1_h2_verdict.json`.
The exploratory pilot (`explore/`) used seed 0 and one target permutation; H1/H2 use seeds 0–2 and
new target permutations (rng 2000 + seed), so no pilot draw is reused.

## Fixed settings (shared with G1/G2 unless stated)
- Domains: turbofan (C-MAPSS dev shifts FD001→FD002, FD002→FD001, FD001→FD003) and battery
  (leave-one-batch-out, 3 folds). Reserved shifts and the third domain are untouched (H4).
- Source model: G1/G2 CNN, pinball loss, trained on a random 80% of source units (rng 1000 + seed),
  same epochs and windows as G1/G2. Battery z-scoring per side, label-free, as in G1/G2.
- Target units per seed: permutation with rng 2000 + seed. Labelled (failed) units = first k;
  evaluation units = every unit after position 16 (the same evaluation set for both k).
- α = 0.10. k ∈ {10, 16} (see A1).
- Fine-tuning: from the source weights, Adam lr 3e-4, batch 128, 20 epochs, pinball loss.

## Methods
1. **recal** — source model, CQR calibrated on the windows of the k labelled units (window-pooled).
2. **xft_pooled** — k leave-one-unit-out fine-tunes; each fold model scores its held-out unit;
   evaluation interval = fold-mean lower/upper ± the window-pooled conformal quantile of all
   out-of-fold scores.
3. **xft_hj+ (the proposed method)** — hierarchical jackknife+ over units (Lee, Barber & Willett
   2023). For an evaluation window x and fold model i (unit i held out, m_i scored windows, scores
   R_ij = max(lo_{-i} − y, y − hi_{-i})), the upper end is the weighted (1 − α) quantile of the values
   hi_{-i}(x) + R_ij, each with weight 1 / ((k + 1) m_i), plus a point mass 1/(k + 1) at +∞; the lower
   end is the weighted α quantile of lo_{-i}(x) − R_ij with the point mass at −∞. Guarantee
   (unit-level, marginal over a random new unit and a random window of it): coverage ≥ 1 − 2α.

## Metrics
Primary coverage and width are **unit-weighted**: mean over evaluation units of the within-unit
coverage (or width), which is the quantity the guarantee is about. Window-pooled values are also
reported. Infinite intervals count as infinite width.

## Aggregation
For each domain, average over 3 folds × 3 seeds × 2 values of k (18 runs). "Worst fold" = the
lowest fold mean (over seeds and k).

## Pass rules
- **H1 (headroom):** in both domains, mean width(xft_pooled) / mean width(recal) ≤ 0.75.
- **H2 (validity at useful width):** in both domains, xft_hj+ mean coverage ≥ 0.88, worst fold
  ≥ 0.80, and mean width(xft_hj+) / mean width(recal) ≤ 0.85.
- H3 (baselines) and H4 (reserved shifts + third domain) are defined in PHASE1_REPORT.md §10.5 and run
  only if H1 and H2 pass.

## Amendments
**A1 (2026-12-15, before any run).** The approved grid was k ∈ {8, 16}. With α = 0.10, the
hierarchical jackknife+ puts mass 1/(k + 1) at infinity, which is larger than α whenever k ≤ 8, so
its intervals are infinite by construction at k = 8. This would decide H2 by arithmetic, not data.
k = 8 replaced by k = 10, the smallest even k with 1/(k + 1) ≤ α. Pass rules unchanged.

## Result (2026-12-15) — H1 FAIL, H2 FAIL (both rules require both domains)

Source: `results/h1_h2_runs.csv` (18 runs per method per domain, complete), `results/h1_h2_verdict.json`.
Unit-weighted coverage / width, mean over 3 folds x 3 seeds x k in {10, 16}:

| Domain | recal | xft_pooled | xft_hj+ (proposed) | H1 ratio (<=0.75) | H2 width ratio (<=0.85) | H2 coverage (>=0.88; worst fold >=0.80) |
|---|---|---|---|---|---|---|
| Turbofan | 0.888 / 110.7 | 0.915 / 86.0 | 0.976 / 124.8 | 0.777 FAIL | 1.127 FAIL | 0.976; worst 0.968 pass |
| Battery | 0.882 / 1180 | 0.862 / 474 | 0.957 / 772 | 0.402 pass | 0.654 pass | 0.957; worst 0.935 pass |

- Battery passes every clause. Turbofan fails H1 narrowly (0.777) and H2 clearly: the unit-valid
  intervals are over-conservative (0.976 coverage) and 13% wider than recalibration-only.
- No infinite intervals. Verdict stands as computed; no rule changed after the run.
