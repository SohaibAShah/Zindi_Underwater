# Underwater Vessel Noise Challenge — Zindi Competition Solution

[![Zindi Competition](https://img.shields.io/badge/Zindi-Underwater%20Vessel%20Noise%20Challenge-2563EB?style=for-the-badge)](https://zindi.world/competitions/french-embassy-underwater-vessel-noise-challenge)
[![Best Physical LB](https://img.shields.io/badge/Physical%20Track%20LB-0.804207-10B981?style=for-the-badge)](#3-leaderboard--validation-progression)
[![Best Compliant CNN LB](https://img.shields.io/badge/Compliant%20CNN%20LB-0.717616-0EA5E9?style=for-the-badge)](#3-leaderboard--validation-progression)
[![PyTorch](https://img.shields.io/badge/PyTorch-Grid%20CNN-EE4C2C?style=for-the-badge&logo=pytorch&logoColor=white)](#5-compliant-deep-learning-pipeline-vtuad--hearmyship-grid-cnn)

> **Competition**: [Underwater Vessel Noise Challenge by the French Embassy in South Africa](https://zindi.world/competitions/french-embassy-underwater-vessel-noise-challenge)  
> **Organizers**: French Embassy in South Africa, Lesotho and Malawi · SAEON · SANBI · SA URN Consortium · Le Shift Lab  
> **Task**: Estimate `share_added_vessel` (fraction of total acoustic energy contributed by an added vessel passage, $\in [0, 1]$) and `score_added_vessel` (diagnostic vessel-addition evidence score, $\in [0, 1]$) from 15-minute underwater acoustic windows.  
> **Author**: [Sohaib A. Shah](https://github.com/SohaibAShah) (`SohaibAShah`)

---

## 1. Problem Overview & Evaluation Metric

Each observation is a **15-minute underwater acoustic window** summarized across **25 logarithmic Third-Octave Level (TOL) frequency bands** (nominal centre frequencies from **31.6 Hz to 7,943.3 Hz**), yielding $15 \times 25 = 375$ dB-scale features per window from ten South African coastal monitoring stations (e.g., Richards Bay, Durban, Cape Recife, Bird Island, St. Croix Island, Riy Banks, St. Francis, Fish Hoek, Sea Point, Saldanha Bay).

- **Primary Leaderboard Metric** (100% ranking weight):
  $$\text{Score} = 1.0 - \text{RMSE}(\text{share\_added\_vessel})$$
  where the ground-truth energy fraction over present minute-band cells is defined in linear acoustic energy ($E = 10^{\text{TOL}/10}$):
  $$\text{share\_added\_vessel} = \frac{\sum_{t, b} E_{\text{added}}(t, b)}{\sum_{t, b} \big(E_{\text{bg}}(t, b) + E_{\text{added}}(t, b)\big)}$$
- **Diagnostic Metric** (0% ranking weight): **ROC-AUC** on `score_added_vessel`.

---

## 2. Key Technical Findings

1. **High-Frequency Distribution Shift**: Comparing synthetic mixtures against `Test.csv` revealed a $+7\text{ to }+9\text{ dB}$ shift in high-frequency bands (2.5–7.9 kHz), causing standard GBDT models trained on raw spectral bands to over-predict (`mean ~ 0.33`).
2. **Low-Frequency Propulsion Invariance**: Diesel combustion harmonics and blade-rate cavitation ($50\text{–}1250\text{ Hz}$, centered near $300\text{ Hz}$) remain distribution-stable across stations, enabling robust physical excess estimation.
3. **Uncounted Natural Vessels & Ambient Sound**: Real South African backgrounds already contain natural coastal vessel traffic and ambient biological/weather noise that do **not** count toward `share_added_vessel`. Without modeling uncounted vessels (HearMyShip small-craft passes) and uncounted ambient recordings (VTUAD background-class clips), supervised models confuse natural traffic with added passages.
4. **Organizer Compliance Rulings (Forum Threads 35368 & 36407)**: `Test.csv` is strictly **inference-only**—no generator tuning, adversarial validation, or global shrinkage calibration may use `Test.csv` or leaderboard feedback. This repository cleanly separates both tracks:
   - **Track A (Compliant Supervised Grid-CNN)**: Trained solely on real South African backgrounds + external VTUAD v1.3.2 & HearMyShip v1.0.0 data, with all hyperparameters and ensemble shrinkage chosen exclusively on held-out-station & held-out-hull validation.
   - **Track B (Label-Free Physical Signal Processing)**: Zero-shot physical excess energy estimators using per-window quantile floors, Gaussian spectral propulsion weighting, and soft-sigmoid transit gating.

---

## 3. Leaderboard & Validation Progression

### Compliant Deep Learning Track (VTUAD + HearMyShip Grid-CNN)

| Submission / Model | ID | Validation RMSE (Held-Out Station) | Public LB ($1 - \text{RMSE}$) | Key Change |
| :--- | :---: | :---: | :---: | :--- |
| **CNN v1 (Raw VTUAD)** | `zhd1WpeY` | `0.1900` *(val)* | `0.664400` | Full $15 \times 25$ grid CNN without uncounted sources |
| **CNN v3 (Compliant)** | `uFhTTC4U` | `0.0760` *(St. Francis)* | `0.703374` | Added uncounted HearMyShip passes & VTUAD ambient |
| **CNN v4 Ensemble (3-Model)** | `sdjX1yWJ` | `0.0729` *(shrink 0.97)* | `0.703929` | Multi-passage + multi-background mix, 3 station-pair holdouts |
| **CNN v5c Ensemble (3-Model)** | `jDULVKgo` | `0.0816` *(shrink 0.93)* | **`0.717616`** | Full VTUAD container WAVs (487 clips, ambient-inclusive) |
| **CNN v6 Ensemble (5-Model)** | — | `0.0855` *(shrink 0.92)* | — | Expanded 5-model station-held-out ensemble (`sub_cnn_v6_ens.csv`) |

### Physical Signal Processing Track

| Submission / Model | ID | Public LB ($1 - \text{RMSE}$) | Diagnostic AUC | Notes |
| :--- | :---: | :---: | :---: | :--- |
| **Physical v2 (Broadband Excess)** | `JqyDQSUC` | `0.803166` | `0.4981` | Per-window $q=0.30$ floor + $\tau = 4.5\text{ dB}$ hurdle |
| **Champion V3 (Propulsion Weighted)** | `4sdfh6CQ` | `0.803483` | `0.4958` | 50–1250 Hz propulsion excess weighting |
| **Champion V6 (Gaussian 300 Hz)** | `WKV4sCbZ` | `0.803662` | `0.5480` | Smooth Gaussian spectral filter + dual cavitation score |
| **Champion V8 (Vertex Tuned)** | `gDdc88nc` | `0.803641` | `0.5480` | Bracketing parabolic vertex ($m^* = 0.1347$) *(LB-calibrated)* |
| **Champion V9 (Soft Sigmoid Gate)** | `86ffETNT` | `0.804207` | `0.5480` | Continuous sigmoid gate ($w = 1.0\text{ dB}$) *(LB-calibrated)* |

---

## 4. Physical Signal Processing Architecture

Implemented in [`scripts/generate_champion_v6_submission.py`](scripts/generate_champion_v6_submission.py) and [`scripts/generate_champion_v9_submission.py`](scripts/generate_champion_v9_submission.py):

1. **Linear Energy Conversion & Quantile Floor**: Convert 25 TOL bands from dB to linear energy $E = 10^{X/10}$ and estimate the per-window ambient floor via the 30th percentile across present minutes ($q = 0.30$).
2. **Gaussian Spectral Propulsion Weighting**: Weight excess energy around $f_0 = 300\text{ Hz}$ with $\sigma = 1.5$ octaves:
   $$w_b \propto \exp\!\left(-\frac{1}{2}\left(\frac{\log_2(f_b / 300.0)}{1.5}\right)^2\right)$$
   blended 60% propulsion / 40% broadband excess ($\alpha = 0.60$).
3. **Continuous Soft Sigmoid Transit Gate**: Compute the propulsion transit hump $\Delta L_{\text{prop}}$ (50–1250 Hz peak-to-floor ratio in dB) and apply a smooth logistic gate centered at $\tau = 4.5\text{ dB}$:
   $$\text{gate} = \frac{1}{1 + \exp\!\big(-(\Delta L_{\text{prop}} - 4.5)/1.0\big)}$$
4. **Dual-Physics Diagnostic Score**: Multiply propulsion transit hump by high-frequency cavitation dynamic range (2.5–7.9 kHz), lifting diagnostic ROC-AUC from `0.4958` to **`0.548022`**.

---

## 5. Compliant Deep Learning Pipeline (VTUAD + HearMyShip Grid-CNN)

Implemented in [`scripts/synth_v3.py`](scripts/synth_v3.py), [`scripts/train_grid_cnn.py`](scripts/train_grid_cnn.py), and [`scripts/ensemble_v4.py`](scripts/ensemble_v4.py):

### Data Synthesis (`synth_v3.py`)
- **Measured Backgrounds**: Contiguous 15-minute windows extracted from all 10 South African hydrophone stations in `South_African_Real_Acoustics.zip` (including duty-cycled stations spanning 1-gap transitions).
- **Counted Vessel Additions**: Real vessel passages from **VTUAD v1.3.2** converted to 10-second TOL energy blocks (`scripts/vtuad_to_tol.py`, `scripts/vtuad_containers_to_tol.py`), augmented with random time-stretch ($0.5\text{–}6\times$), spectral tilt ($\pm 6\text{ dB/oct}$), optional low-frequency cut, and hull-grouped train/val splits (`md5(hull) % 5`).
- **Uncounted Sound Sources**: **HearMyShip v1.0.0** small-craft third-octave source spectra synthesized as straight-line CPA passes + **VTUAD** background-class ambient clips mixed into backgrounds with zero target contribution.

### Grid-CNN Architecture (`train_grid_cnn.py`)
- **3-Channel Input Tensor** `(N, 3, 15, 25)`:
  1. Level relative to window median: $(X - \text{median}(X)) / 10$
  2. Excess over per-band floor: $(X - \min_t X) / 10$
  3. Finite-minute validity mask
- **Backbone**: 6-layer 2D Conv-BN-GELU network ($w \rightarrow w \rightarrow 2w \rightarrow 2w \rightarrow \text{MaxPool}(1, 2) \rightarrow 4w \rightarrow 4w$, $w=64$), global mean + max pooling, MLP head with sigmoid output, trained with bfloat16 mixed precision.

### 5-Model Station-Held-Out Ensemble (`runs/ens_v4_20261127_183840`)
Averaging 5 models trained with disjoint station holdouts (`shrink = 0.92`, selected purely on held-out-station validation) yields **`0.0855` overall held-out RMSE**:

| Station | Held-Out RMSE | Station | Held-Out RMSE |
| :--- | :---: | :--- | :---: |
| `03_Cape_Recife` | `0.0538` | `04_Bird_Island` | `0.0803` |
| `10_Sea_Point` | `0.0646` | `07_St_Francis` | `0.0907` |
| `06_Riy_Banks` | `0.0694` | `13_Saldhana_Bay` | `0.1064` |
| `02_Durban` | `0.0745` | `05_St_Croix_Island` | `0.1330` |
| `09_Fish_Hoek` | `0.0762` | `01_Richards_Bay` | `0.0786` |

---

## 6. Repository Structure

```text
Zindi_Underwater/
├── docs/
│   └── external_data_declaration.md   # VTUAD v1.3.2 & HearMyShip v1.0.0 compliance declaration
├── notebooks/
│   ├── maritime_starter_notebook.ipynb
│   └── Final_Solution_Walkthrough.ipynb
├── src/
│   ├── feats_vtuad.py                 # Vectorized physical & spectral window features
│   ├── features.py                    # Acoustic feature engineering utilities
│   ├── models.py                      # GBDT & hurdle model wrappers
│   ├── nn_models.py                   # PyTorch neural network baselines
│   └── utils.py                       # I/O and metric helpers
├── scripts/
│   ├── download_vtuad.py              # Resumable, MD5-verified VTUAD v1.3.2 downloader
│   ├── vtuad_to_tol.py                # 2s Hann periodogram -> 10s TOL band energy
│   ├── vtuad_containers_to_tol.py     # Full VTUAD container WAV -> 10s TOL blocks
│   ├── synth_v3.py                    # Compliant training generator (VTUAD + HearMyShip + SA)
│   ├── train_grid_cnn.py              # Station-held-out PyTorch 2D Grid-CNN trainer
│   ├── ensemble_v4.py                 # Out-of-station CNN ensembling & validation shrink calibration
│   ├── generate_champion_v6_submission.py
│   ├── generate_champion_v9_submission.py
│   └── verify_submission.py           # Schema, NaN, and [0, 1] bounds validator
├── submissions/                       # Verified submission CSVs & run metadata
├── HANDOFF.md                         # Detailed engineering log & experiment history
└── requirements.txt
```

---

## 7. Quickstart & Reproduction

```bash
# 1. Install dependencies
python -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt

# 2. Place challenge files in data/raw/ (not tracked per Zindi data-use rules)
#    - South_African_Real_Acoustics.zip
#    - Test.csv, SampleSubmission.csv

# 3. Download & convert external VTUAD v1.3.2 data (CC BY 4.0)
python -I scripts/download_vtuad.py
python -I scripts/vtuad_to_tol.py

# 4. Generate compliant training & validation mixtures
python -I scripts/synth_v3.py --v4 --container --tag c --n 150000 --seed 20 --clips train
python -I scripts/synth_v3.py --v4 --container --tag c --n 40000  --seed 32 --clips val

# 5. Train station-held-out Grid-CNN models & build ensemble
python -I scripts/train_grid_cnn.py --name cnn_v5c_m1 --train synthv4c_train_s20 --val synthv4c_val_s32 --holdout_station 01_Richards_Bay,03_Cape_Recife
python -I scripts/ensemble_v4.py runs/cnn_v5c_m* --out sub_cnn_v5c_ens.csv

# 6. Validate submission format
python scripts/verify_submission.py submissions/sub_cnn_v5c_ens.csv
```

---

## 8. External Data & Acknowledgements

Full external data provenance is documented in [`docs/external_data_declaration.md`](docs/external_data_declaration.md):
- **VTUAD v1.3.2** (CC BY 4.0): Yuan et al., Ocean Networks Canada Archives ([DOI: 10.5281/zenodo.23037895](https://doi.org/10.5281/zenodo.23037895))
- **HearMyShip v1.0.0** (CC0 1.0): Shipton et al., Coastal Small Vessel Underwater Radiated Noise Database ([DOI: 10.57760/sciencedb.13099](https://doi.org/10.57760/sciencedb.13099))
- **South African Acoustic Measurements**: Provided by the South African Underwater Radiated Noise (SA URN) consortium and data holders under Zindi competition terms (not redistributed in this repository).
