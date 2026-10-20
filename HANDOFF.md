# HANDOFF - Zindi French Embassy Underwater Vessel Noise Challenge

Last updated 2026-10-20. Read this, then `train.py` and `scripts/cv_harness.py`.

## 1. Challenge & Objectives
- **Competition**: [Underwater Vessel Noise Challenge by the French Embassy in South Africa](https://zindi.world/competitions/french-embassy-underwater-vessel-noise-challenge)
- **Objective**: Predict `share_added_vessel` (fraction of total acoustic energy from added vessel) and diagnostic presence evidence `score_added_vessel` for 1,500 test windows.
- **Input Data**: 15-minute observation windows across 25 Third-Octave Level (TOL) bands (31.6 Hz to 7943.3 Hz), totaling 375 acoustic features per row.
- **Primary Metric**: $\text{Leaderboard Score} = 1.0 - \text{RMSE}(\text{share\_added\_vessel})$ (Higher is better, perfect = 1.0).
- **Diagnostic Metric**: ROC-AUC on `score_added_vessel` (diagnostic only, does not determine leaderboard rank).

## 2. Public Leaderboard Progression
| Submission | Public Score ($1 - \text{RMSE}$) | Share RMSE | Score Added Vessel (AUC) | Rank | Notes |
| :--- | :---: | :---: | :---: | :---: | :--- |
| **Sub 1 (Single Regressor)** | `0.742960353` | `0.257039646` | `0.518600000` | 96 | Initial single regressor; penalized on zero-windows |
| **Sub 2 (Two-Stage Hurdle v1)** | `0.761896787` | `0.238103212` | `0.493755555` | 88 | **+0.0189 score gain! Moved up 8 ranks** |
| **Rank 1 Benchmark (ruicodex)** | `0.872031472` | `0.127968527` | `0.713088888` | 1 | Target to beat |

## 3. Forensic Diagnosis of Submission 2
- **The Gain**: The Two-Stage Hurdle architecture immediately dropped test RMSE from `0.2570` down to `0.2381` (+0.0189 score gain), confirming that zero-inflated hurdle modeling is the correct architectural path.
- **The Diagnostic Signal**: `score_added_vessel` scored `0.493755555` (near 0.50). Feature importance analysis of Stage 1 revealed that the classifier over-indexed on center-minute columns (`m07_TOL_7943.3`, `m08_TOL_7943.3`) because the initial synthesizer placed vessels exclusively in minutes 3.5–10.5. In `Test.csv`, vessels pass at arbitrary minutes ($t \in [0, 14]$), causing position-dependent misclassifications.
- **The Physical Benchmark Discovery**: Computing physical excess energy share on `Test.csv` yielded a mean of `0.712553`, matching Rank 1 ruicodex's `Score Added Vessel = 0.713088888` almost identically!

## 4. Architectural Enhancements in v3.0
1. **Background Diversity**: Ingests background acoustics across ALL 10 coastal monitoring stations (223,709 records pool from `South_African_Real_Acoustics.zip`).
2. **Time-Invariant Passage Generator**: Simulates realistic transit dynamics across the full 15 minutes:
   - Arbitrary CPA centers $t \in [1, 13]$.
   - Fast passages (1-3 min), standard passages (3-6 min), slow cargo transits (6-12 min), entering/exiting profiles, and continuous cruising.
   - Realistic vessel classes (cargo low-frequency diesel, fishing boat cavitation humps, high-speed craft).
3. **86 Time-Invariant Domain Physics Features (`--feature-mode domain_only`)**:
   - Strips away position-dependent raw columns (`m01_TOL_...` to `m15_TOL_...`).
   - Models learn exclusively from physical acoustic invariants:
     - `phys_excess_energy_share` (unsupervised excess energy above 10th percentile floor).
     - `subband_low_share`, `subband_low_to_high_ratio`, `subband_low_to_mid_ratio`.
     - `top1_energy_share`, `top3_energy_share`, `top5_energy_share`, `max_rolling_3min_share`.
     - `peak_to_min_ratio`, `peak_to_median_ratio`, `p90_to_p10_ratio`.
     - `mean_band_dyn_range`, `low_bands_mean_dyn_range`.
     - `spectral_slope_db`, `spectral_centroid`, `spectral_rolloff_85`.
   - Guaranteed 100% finite (numerical bounds on kurtosis/skewness via envelope normalization).

## 5. 5-Fold Cross-Validation Benchmark (Seed: 42, Domain Features Only)
- **Baseline Ridge**: RMSE `0.07936` | Score `0.92064`
- **LightGBM Hurdle**: AUC `0.99692` | RMSE `0.04815` | Score `0.95185`
- **XGBoost Hurdle**: AUC `0.99753` | RMSE `0.04914` | Score `0.95086`
- **CatBoost Hurdle**: AUC `0.99771` | RMSE `0.04948` | Score `0.95052`
- **Equal Hurdle Ensemble**: AUC `0.99785` | RMSE `0.04790` | Score `0.95210`
- **Optimal Weighted Hurdle (60.3% LGB + 13.9% XGB + 25.8% CB)**:
  - **OOF Score ($1 - \text{RMSE}$)**: **`0.95228`**
  - **OOF RMSE**: **`0.04772`**
  - **Stage 1 AUC**: **`0.99777`**

## 6. Generated & Verified Submissions
- `submissions/sub_hurdle_ensemble_weighted.csv` (**PRIMARY RECOMMENDED SUBMISSION**):
  - Exactly 1,500 test rows matching `Test.csv`.
  - Columns: `ID`, `share_added_vessel`, `score_added_vessel`.
  - `share_added_vessel`: min = `0.000186`, mean = `0.244475`, max = `0.616423`, median = `0.235695`.
  - `score_added_vessel`: min = `0.001655`, mean = `0.796697`, max = `0.999008`.
  - Zero NaNs, strictly bounded in $[0.0, 1.0]$. Verified with `scripts/verify_submission.py`.

## 7. Execution Commands
```bash
# Run training pipeline with time-invariant domain physics
python train.py --seed 42 --feature-mode domain_only

# Verify submission file
python scripts/verify_submission.py submissions/sub_hurdle_ensemble_weighted.csv
```
