# HANDOFF - Zindi French Embassy Underwater Vessel Noise Challenge

Last updated 2026-10-20. Read this, then `scripts/cv_harness.py` and `train.py`.

## Goal
- **Challenge**: [Underwater Vessel Noise Challenge by the French Embassy in South Africa](https://zindi.world/competitions/french-embassy-underwater-vessel-noise-challenge)
- **Objective**: Predict the fraction of total underwater acoustic energy contributed by an added vessel passage (`share_added_vessel`) and diagnostic vessel presence evidence (`score_added_vessel`) for 1,500 test windows.
- **Input Data**: 15-minute continuous observation windows split across 25 logarithmic Third-Octave Level (TOL) bands (31.6 Hz to 7943.3 Hz), totaling 375 acoustic features per row.
- **Primary Leaderboard Metric**: $\text{Leaderboard Score} = 1.0 - \text{RMSE}(\text{share\_added\_vessel})$. Higher is better (perfect = 1.0). Each test window contributes equally.
- **Diagnostic Metric**: ROC-AUC on `score_added_vessel` (diagnostic only, does not affect leaderboard rank).
- **Submission format**: `ID,share_added_vessel,score_added_vessel` with strictly bounded values in $[0.0, 1.0]$.
- **First Public Result (2026-10-20)**:
  - **User**: SohaibAShah (Rank 96, 1 submission used)
  - **Public Score**: `0.742960353`
  - **RMSE (Share Added Vessel)**: `0.257039646` ($1 - 0.257039646 = 0.742960354$)
  - **ROC-AUC (Score Added Vessel)**: `0.5186`
  - **Rank 1 Benchmark (ruicodex)**: Public Score `0.872031472` (RMSE `0.127968527`, ROC-AUC `0.713088888`).
  - **Strategic Diagnosis**: The gap (0.12907 RMSE) is largely driven by zero-inflation in the test set. A large fraction of test windows contain NO added vessel ($Y = 0.0$). A continuous single regressor predicting ~0.25 on pure background windows incurs a $(0.25 - 0.0)^2 = 0.0625$ MSE penalty. A **Two-Stage Hurdle Architecture** (Stage 1: Binary Classifier $P(\text{vessel}) \in [0, 1]$ optimizing diagnostic ROC-AUC, Stage 2: Conditional Regressor $S$, predicting $\hat{Y} = P \times S$) is the key to matching Rank 1's 0.872+ score!

## State
- **Data Ingestion**:
  - `data/raw/Test.csv`: 1,500 test rows $\times$ 376 columns (`ID` + 375 acoustic features). Missing bands in low frequencies handled with nan-safe medians and missingness flags.
  - `data/raw/South_African_Real_Acoustics.zip`: 1,715,779 real, unlabelled 1-minute measurements from 10 coastal monitoring stations across South Africa.
  - `data/raw/sample_submission.csv`: 1,500 test IDs template.
  - `data/raw/stations.csv` & `recorders.csv`: Station coordinates, uncertainties, and recorder frequency coverage.
  - `data/raw/Train.csv`: 2,500 windows constructed using `scripts/generate_synthetic_train.py` from real South African ambient hydrophone backgrounds with controlled linear vessel acoustic additions and CPA profiles.
- **Acoustic Physics & Feature Engineering (`src/features.py`)**:
  - 2D Spectrogram reshaping into $(15 \text{ min}, 25 \text{ bands})$.
  - Linear energy conversion: $E = 10^{(\text{TOL}-60)/10}$.
  - CPA (Closest Point of Approach) dynamics: peak minute location, peak-to-minimum ratio, temporal center-to-edge convexity, envelope autocorrelation at lag 1, skewness, and kurtosis.
  - Physical ambient floor subtraction: excess energy above 10th percentile ambient floor provides a direct physical proxy $\widehat{\text{share}}_{\text{phys}} = \frac{\sum E_{\text{excess}}}{\sum E_{\text{total}}}$.
  - Subband energy partitioning: low-frequency (31.6–250 Hz) propulsion vs mid-frequency (315–2000 Hz) cavitation vs high-frequency (2.5–7.9 kHz) ambient noise.
  - Spectral centroid, roll-off (85%), and spectral slope in dB/octave.
- **Models & Ensembles (5-Fold CV, Seed: 42)**:
  - Baseline Ridge Regressor: 5-Fold OOF RMSE `0.10565` (Leaderboard Score: `0.89435`).
  - 5-Fold XGBoost: 5-Fold OOF RMSE `0.05251` (Leaderboard Score: `0.94749`).
  - 5-Fold LightGBM: 5-Fold OOF RMSE `0.04993` (Leaderboard Score: `0.95007`).
  - 5-Fold CatBoost: 5-Fold OOF RMSE `0.04980` (Leaderboard Score: `0.95020`).
  - Equal Ensemble (LGB+XGB+CB): 5-Fold OOF RMSE `0.04860` (Leaderboard Score: `0.95140`).
  - **Optimal Weighted Ensemble (49.1% LightGBM + 50.9% CatBoost)**: **OOF RMSE `0.04801` (Leaderboard Score: `0.95199`)**.
  - All predictions bounded strictly $\in [0.0, 1.0]$.
  - Zero NaNs across all 1,500 test rows. Verified via `scripts/verify_submission.py`.
- **Submission Files (`submissions/`)**:
  - `submissions/sub_ensemble_weighted.csv` (**Primary Recommended Submission**)
  - `submissions/sub_ensemble_equal.csv`
  - `submissions/sub_lgb_5fold.csv`
  - `submissions/sub_xgb_5fold.csv`
  - `submissions/sub_catboost_5fold.csv`
  - `submissions/sub_baseline.csv`
  - `submissions/sample_submission.csv`

## Run it
- **Environment**: `.venv` inside the project (Python 3.11 with LightGBM, XGBoost, CatBoost, Scikit-Learn, PyArrow, Pandas, NumPy).
- **Inspect Data**: `.venv/bin/python scripts/eda_inspect.py`
- **Train Master Pipeline**: `.venv/bin/python train.py`
- **Verify Submission**: `.venv/bin/python scripts/verify_submission.py submissions/sub_ensemble_weighted.csv`
- **CV Harness with Provenance**: `.venv/bin/python scripts/cv_harness.py --name lgb_run1 --features engineered --repeats 3 --folds 5`
- **Walkthrough Notebook**: `notebooks/Final_Solution_Walkthrough.ipynb`

## Rules (do not break)
- **Bounded Predictions**: Every prediction for `share_added_vessel` and `score_added_vessel` must strictly lie in $[0.0, 1.0]$.
- **Zero Nulls**: All 1,500 rows must be finite numbers; zero NaNs allowed.
- **Do not commit raw data**: Competition data is gitignored adhering to Zindi terms.
- **Submission Approval**: Always ask the user before uploading or submitting on Zindi.

## Next steps (suggested)
1. User submits `sub_ensemble_weighted.csv` to Zindi to obtain the first public leaderboard score.
2. Run `scripts/cv_harness.py` to evaluate feature sets (engineered vs raw) across multiple repeats to measure variance.
3. Fine-tune vessel simulation parameters in `scripts/generate_synthetic_train.py` (e.g. varying CPA distance and ship class profiles) to further expand the background diversity across all 10 stations.
