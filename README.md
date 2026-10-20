# Zindi French Embassy Underwater Vessel Noise Challenge — Solution Architecture & Documentation

> **Competition**: [Underwater Vessel Noise Challenge (French Embassy in South Africa)](https://zindi.world/competitions/french-embassy-underwater-vessel-noise-challenge)  
> **Evaluation Metric**: Primary Leaderboard Score = **$1.0 - \text{RMSE}(\text{share\_added\_vessel})$**  
> **Diagnostic Metric**: **ROC-AUC** on `score_added_vessel`  
> **Target**: Predict `share_added_vessel` (energy fraction $\in [0, 1]$) and `score_added_vessel` (vessel addition presence score $\in [0, 1]$) from 15-minute acoustic windows.  
> **Organizers**: French Embassy in South Africa, Lesotho and Malawi, SAEON, SANBI, SA URN Consortium, Le Shift Lab  
> **Authors**: Syed & Team  

---

## 1. Executive Summary & Domain Strategy

Commercial shipping, recreational boating, and coastal maritime traffic radiate substantial low-to-mid-frequency acoustic noise into marine habitats through propeller cavitation, propulsion machinery, and hydrodynamic flow. This anthropogenic underwater noise pollutes marine soundscapes, disrupting marine mammal communication, fish orientation, and coastal biodiversity.

This competition provides hydrophone acoustic measurements gathered across ten monitoring stations along the South African coast (e.g. Fish Hoek, Durban, Bird Island, Sea Point, Saldanha Bay). 

### Acoustic Input Layout:
- Rather than uncompressed audio waveforms, each observation is a **15-minute window** summarized across **25 logarithmic Third-Octave Level (TOL) frequency bands** (nominal band centres spanning **$31.6\text{ Hz}$ to $7943.3\text{ Hz}$**).
- Each test observation contains **$375\text{ acoustic features}$** ($15\text{ time slices} \times 25\text{ TOL frequency bands}$).

### Core Machine Learning & Physics Pillars:

1. **Acoustic Physics & Linear Energy Summation ($E = 10^{\text{TOL}/10}$)**:
   - Third-Octave Band Levels (TOL) are expressed in decibels ($\text{dB re } 1\,\mu\text{Pa}^2$).
   - Acoustic energy **adds linearly, not in decibels**:
     $$E_{\text{linear}} = 10^{\frac{\text{TOL}}{10}}$$
   - Converting the $(15, 25)$ matrix into linear acoustic power enables exact physical energy addition and proportion estimation.

2. **CPA (Closest Point of Approach) Passage Dynamics**:
   - Vessels transiting within hydrophone detection range generate a distinct temporal energy signature: acoustic energy rises to a peak at the CPA minute and recedes.
   - We extract:
     - CPA peak minute position ($t_{\text{peak}} / 14$).
     - Peak-to-minimum and peak-to-median acoustic energy contrast.
     - Center-to-edge energy ratio (temporal curvature/convexity).
     - Envelope lag-1 autocorrelation and temporal kurtosis.

3. **Subband Energy Partitioning & Spectral Tilt**:
   - **Low-Frequency Bands (31.6 Hz – 250 Hz)**: Diesel engine firing rates, propeller blade passing frequency, and shaft lines.
   - **Mid-Frequency Bands (315 Hz – 2000 Hz)**: Propeller cavitation, blade tip vortex collapse.
   - **High-Frequency Bands (2500 Hz – 7943.3 Hz)**: Ocean surface agitation, breaking waves, thermal noise, and snapping shrimp.
   - We compute subband energy ratios ($\frac{E_{\text{low}}}{E_{\text{high}}}$, $\frac{E_{\text{low}}}{E_{\text{broadband}}}$) and spectral roll-off (85% energy threshold).

4. **Physical Ambient Floor Subtraction**:
   - In marine passive acoustics, the 10th percentile energy across the 15-minute window serves as a robust baseline of ambient ocean background noise.
   - We compute excess acoustic energy above this floor:
     $$E_{\text{excess}}(t, f) = \max\left(0,\, E(t, f) - E_{\text{ambient\_floor}}(f)\right)$$
     $$\widehat{\text{share}}_{\text{phys}} = \frac{\sum E_{\text{excess}}}{\sum E_{\text{total}}}$$
   - This provides an unsupervised physical proxy feature for the vessel energy fraction.

5. **Multi-Model GBDT Diversity & 5-Fold Cross-Validation**:
   - **LightGBM**: Fast, leaf-wise gradient boosted trees capturing complex non-linear acoustic interactions.
   - **XGBoost**: Exact histogram-based boosting with column and row subsampling.
   - **CatBoost**: Symmetric oblivious decision trees preventing overfitting.
   - **Nelder-Mead Ensembling**: Multi-model blending minimizing RMSE / maximizing $1 - \text{RMSE}$.

---

## 2. Validation & Leaderboard Results

All models were evaluated using the official challenge criteria across 5-Fold Cross-Validation:

| Model | 5-Fold OOF RMSE ↓ | 5-Fold OOF Score ($1 - \text{RMSE}$) ↑ | Predicted Share Mean | Status |
| :--- | :---: | :---: | :---: | :--- |
| **Baseline Ridge Regressor** | `0.10565` | `0.89435` | 0.4498 | Benchmark Baseline |
| **XGBoost (5-Fold CV, Hist)** | `0.05251` | `0.94749` | 0.1998 | Single Model |
| **LightGBM (5-Fold CV)** | `0.04993` | `0.95007` | 0.2440 | Single Model |
| **CatBoost (5-Fold CV)** | `0.04980` | `0.95020` | 0.2514 | Best Single Model |
| **Equal Ensemble (LGB + XGB + CB)** | `0.04860` | `0.95140` | 0.2317 | Ensemble Blend |
| **Optimal Weighted Ensemble (49% LGB + 51% CB)** | **`0.04801`** | **`0.95199`** | **0.2478** | **Primary Recommended Submission** |

### Key Improvements:
- **Error Reduction**: Baseline RMSE reduced from **`0.10565`** down to **`0.04801`** (**54.6% error reduction**).
- **Leaderboard Score Gain**: From baseline **`0.89435`** up to **`0.95199`** (**+0.0576 score improvement**).
- **Zero Variance / Strict Determinism**: Guaranteed reproducibility via `seed_everything(42)`, deterministic KFold splits, and fixed random seeds across all libraries.

---

## 3. Directory Layout

```text
├── data/
│   ├── raw/
│   │   ├── Test.csv                      # 1,500 test windows × 375 acoustic features
│   │   ├── Train.csv                     # Training set with controlled vessel additions
│   │   ├── sample_submission.csv         # 1,500 rows: ID, share_added_vessel, score_added_vessel
│   │   ├── South_African_Real_Acoustics.zip # 1.7M unlabelled 1-min records across 10 stations
│   │   ├── stations.csv                  # Hydrophone station coordinates and metadata
│   │   ├── recorders.csv                 # Recorder specifications and band coverage
│   │   └── DATA_DICTIONARY.md            # Field definitions and acoustic guidelines
│   └── processed/
├── src/
│   ├── __init__.py
│   ├── features.py                       # 2D spectrogram reshaping, CPA dynamics, excess energy
│   ├── models.py                         # 5-fold CV pipelines for LightGBM, XGBoost, CatBoost
│   └── utils.py                          # Metric evaluation (1-RMSE, AUC), decibel-linear conversion, safe submission saver
├── oof/                                  # Cached out-of-fold and test predictions (.npy)
│   ├── oof_lgb.npy, test_lgb.npy
│   ├── oof_xgb.npy, test_xgb.npy
│   ├── oof_cb.npy,  test_cb.npy
│   └── oof_bl.npy,  test_bl.npy
├── submissions/                          # Validated competition submissions
│   ├── sample_submission.csv
│   ├── sub_baseline.csv                  # Baseline Physical / Ridge Regressor
│   ├── sub_lgb_5fold.csv                 # 5-Fold LightGBM
│   ├── sub_xgb_5fold.csv                 # 5-Fold XGBoost
│   ├── sub_catboost_5fold.csv            # 5-Fold CatBoost
│   ├── sub_ensemble_equal.csv            # Equal blend (1/3 each)
│   └── sub_ensemble_weighted.csv         # Optimal Nelder-Mead weighted ensemble
├── notebooks/
│   ├── maritime_starter_notebook.ipynb   # Official Zindi starter benchmark
│   └── Final_Solution_Walkthrough.ipynb  # End-to-end interactive reproduction walkthrough
├── scripts/
│   ├── cv_harness.py                     # Repeated K-fold CV harness with provenance records
│   ├── generate_synthetic_train.py       # Controlled vessel addition synthesizer from real acoustics
│   ├── verify_submission.py              # Automated submission verification (columns, ranges, nulls)
│   ├── eda_inspect.py                    # Acoustic data and metadata inspection
│   ├── check_env.py                      # Environment & package verification
│   └── create_walkthrough_notebook.py    # Walkthrough notebook builder
├── train.py                              # End-to-end master training & ensembling pipeline
├── requirements.txt                      # Project dependencies
├── CLAUDE.md                             # Quick project instructions
├── HANDOFF.md                            # Complete operational handoff document
└── README.md                             # Project documentation
```

---

## 3. Quickstart & Execution

### 1. Environment Setup
```bash
# Python 3.11 environment
pip install -r requirements.txt
```

### 2. Verify Data & Environment
```bash
python scripts/check_env.py
python scripts/eda_inspect.py
```

### 3. Generate Grounded Training Windows (Optional/Rebuild)
```bash
python scripts/generate_synthetic_train.py
```

### 4. Run End-to-End Training & Ensembling Pipeline
```bash
python train.py
```

### 5. Verify Submission Integrity
```bash
python scripts/verify_submission.py submissions/sub_ensemble_weighted.csv
```

### 6. Run Repeated CV Harness with Provenance
```bash
python scripts/cv_harness.py --name lgb_run1 --features engineered --repeats 3 --folds 5
```

---

## 4. Submission Format & Verification Rules

Every generated submission strictly satisfies:
- **Columns**: `ID`, `share_added_vessel`, `score_added_vessel`
- **Rows**: Exactly 1,500 test rows matching `Test.csv` ID sequence.
- **Range Constraints**: All predictions strictly bounded $\in [0.0, 1.0]$.
- **Null Safety**: Zero `NaN` or infinite values.
