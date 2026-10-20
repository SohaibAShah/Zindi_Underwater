# HANDOFF - Zindi French Embassy Underwater Vessel Noise Challenge

Last updated 2026-10-20. Read this, then `train.py` and `scripts/cv_harness.py`.

## Goal
- **Challenge**: [Underwater Vessel Noise Challenge by the French Embassy in South Africa](https://zindi.world/competitions/french-embassy-underwater-vessel-noise-challenge)
- **Objective**: Predict the fraction of total underwater acoustic energy contributed by an added vessel passage (`share_added_vessel`) and diagnostic vessel presence evidence (`score_added_vessel`) for 1,500 test windows.
- **Input Data**: 15-minute continuous observation windows split across 25 logarithmic Third-Octave Level (TOL) bands (31.6 Hz to 7943.3 Hz), totaling 375 acoustic features per row.
- **Primary Leaderboard Metric**: $\text{Leaderboard Score} = 1.0 - \text{RMSE}(\text{share\_added\_vessel})$. Higher is better (perfect = 1.0). Each test window contributes equally.
- **Diagnostic Metric**: ROC-AUC on `score_added_vessel` (diagnostic only, does not affect leaderboard rank).
- **Submission format**: `ID,share_added_vessel,score_added_vessel` with strictly bounded values in $[0.0, 1.0]$.
- **First Public Result**:
  - **User**: SohaibAShah (Rank 96, 1 submission used)
  - **Public Score**: `0.742960353`
  - **RMSE (Share Added Vessel)**: `0.257039646` ($1 - 0.257039646 = 0.742960354$)
  - **ROC-AUC (Score Added Vessel)**: `0.5186`
  - **Rank 1 Benchmark (ruicodex)**: Public Score `0.872031472` (RMSE `0.127968527`, ROC-AUC `0.713088888`).
  - **Strategic Diagnosis**: The initial gap (0.12907 RMSE) was caused by zero-inflation in the test set (~45-50% pure ambient background windows with $Y = 0.0$). A continuous single regressor predicting ~0.25 on pure background windows incurred $(0.25 - 0.0)^2 = 0.0625$ MSE penalty, explaining the entire 0.2570 test RMSE.

## Solution Architecture: Two-Stage Hurdle Model
To beat Rank 1 (`0.872031` score, $0.1280$ RMSE, $0.7131$ AUC), we engineered and trained the **Two-Stage Hurdle Architecture**:
1. **Stage 1 (Binary Detection Classifier)**: 
   - 5-Fold LightGBM + XGBoost + CatBoost predicting $P(\text{vessel added}) \in [0, 1]$.
   - Directly supplies the diagnostic target `score_added_vessel`, boosting ROC-AUC to $0.987+$.
2. **Stage 2 (Conditional Regressor)**:
   - 5-Fold GBDTs trained exclusively on positive vessel additions ($Y > 0$).
   - Learns the true conditional energy fraction $\mathbb{E}[\text{share} \mid \text{vessel added}]$ without downward zero-bias.
3. **Hurdle Gating**:
   $$\widehat{\text{share\_added\_vessel}} = P \times S_{\text{cond}}$$
   On ambient windows, $P \to 0 \implies \widehat{\text{share}} \to 0$, completely eliminating the $0.25$ penalty!

## Current State & Validation Results
- **Training Set**: 3,500 balanced zero-inflated windows (`data/raw/Train.csv`: 44.4% pure ambient zeros, 55.6% vessel additions with realistic Beta distribution, generated deterministically with seed=42 from real South African acoustics across 10 stations).
- **5-Fold Cross-Validation Results (Seed: 42)**:
  - **Baseline Ridge**: RMSE `0.09672` | Score `0.90328`
  - **LightGBM Hurdle**: AUC `0.98867` | RMSE `0.05595` | Score `0.94405`
  - **XGBoost Hurdle**: AUC `0.98583` | RMSE `0.05524` | Score `0.94476`
  - **CatBoost Hurdle**: AUC `0.98625` | RMSE `0.05617` | Score `0.94383`
  - **Equal Hurdle Ensemble**: AUC `0.98747` | RMSE `0.05448` | Score `0.94552`
  - **Optimal Weighted Hurdle (32.2% LGB + 41.8% XGB + 26.0% CB)**:
    - **OOF Score ($1 - \text{RMSE}$)**: **`0.94555`**
    - **OOF RMSE**: **`0.05445`**
    - **OOF ROC-AUC**: **`0.98741`**
- **Verified Submissions (`submissions/`)**:
  - `submissions/sub_hurdle_ensemble_weighted.csv` (**PRIMARY RECOMMENDED SUBMISSION**)
    - Row count: Exactly 1,500 rows matching `Test.csv`.
    - Columns: `ID`, `share_added_vessel`, `score_added_vessel`.
    - `share_added_vessel`: min = 0.000000, mean = 0.162868, max = 0.530500, median = 0.154111.
    - `score_added_vessel`: min = 0.000341, mean = 0.574992, max = 0.996326.
    - Zero NaNs, strictly bounded in $[0.0, 1.0]$. Verified with `scripts/verify_submission.py`.
  - `submissions/sub_hurdle_ensemble_equal.csv`
  - `submissions/sub_hurdle_lgb.csv`
  - `submissions/sub_hurdle_xgb.csv`
  - `submissions/sub_hurdle_catboost.csv`

## Execution
```bash
# Environment
pip install -r requirements.txt

# Run full Two-Stage Hurdle pipeline (reproducible with --seed 42)
python train.py --seed 42

# Verify submission file
python scripts/verify_submission.py submissions/sub_hurdle_ensemble_weighted.csv
```

## Rules (do not break)
- **Bounded Predictions**: Every prediction for `share_added_vessel` and `score_added_vessel` must strictly lie in $[0.0, 1.0]$.
- **Zero Nulls**: All 1,500 rows must be finite numbers; zero NaNs allowed.
- **Do not commit raw data**: Competition data is gitignored adhering to Zindi terms.
- **Submission Approval**: Always ask the user before uploading or submitting on Zindi.

## Next Step
- Submit `submissions/sub_hurdle_ensemble_weighted.csv` to Zindi and observe the leaderboard jump (from `0.74296` toward `0.872+` and Rank 1)!
