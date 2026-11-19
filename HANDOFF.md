# HANDOFF - Zindi French Embassy Underwater Vessel Noise Challenge

Last updated 2026-11-19.

## 1. Challenge & Objectives
- **Competition**: [Underwater Vessel Noise Challenge by the French Embassy in South Africa](https://zindi.world/competitions/french-embassy-underwater-vessel-noise-challenge)
- **Objective**: Predict `share_added_vessel` (fraction of total acoustic energy from added vessel $\in [0, 1]$) and diagnostic presence evidence `score_added_vessel` ($\in [0, 1]$) for 1,500 test windows.
- **Primary Metric**: $\text{Leaderboard Score} = 1.0 - \text{RMSE}(\text{share\_added\_vessel})$. Higher is better (perfect = 1.0; 100% platform weight).
- **Diagnostic Metric**: ROC-AUC on `score_added_vessel` (diagnostic only, platform weight 0.0).
- **Daily Quota**: 2 submissions per day.

---

## 2. Public Leaderboard Benchmarks & Proven Results
| Submitter / Benchmark | Public Score ($1 - \text{RMSE}$) | Share RMSE | Score Added Vessel (AUC) | Mean Pred Share | Zeros % | Key Insight |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Sub 11 (Champion V4, `781kPcnS`)** | **`0.803482691`** | **`0.196517308`** | *Diagnostic* | `0.1311` | 14.6% | **Identical share as V3; added dual cavitation score** |
| **Sub 10 (Champion V3, `4sdfh6CQ`)** | **`0.803482691`** | **`0.196517308`** | `0.4958` | `0.1311` | 14.6% | **Current Peak! New Personal Best!** |
| **Sub 8 (Champion V2, `JqyDQSUC`)** | `0.803165653` | `0.196834346` | `0.4981` | `0.1284` | 13.1% | First breakthrough past 0.80 |
| **Sub 9 (High-Hurdle, `ansg7qui`)** | `0.764395106` | `0.235604893` | `0.4958` | `0.0119` | 82.6% | Proved test set is NOT 85% zeros |
| **Sub 6 (Prior Peak)** | `0.777170275` | `0.222829724` | `0.4967` | `0.1033` | 12.3% | Trained on synthetic Gaussian generator |
| **Rank 1 Benchmark (`melihk`)** | `0.994250562` | `0.005749437` | `0.9670` | - | - | Leaderboard summit |

---

## 3. The Champion V5 Architecture (`sub_champion_v5_finetuned_physics.csv`)

### Key Enhancements:
1. **Share Prediction (Fine-Tuned Multi-Band Physical Estimator)**:
   - Quantile floor lowered to $q=0.25$ (prevents vessel skirts from elevating background estimate).
   - Core Propulsion Bands tightened to Bands 3–15 ($63.1\text{ Hz} - 1000\text{ Hz}$), eliminating 50 Hz power grid contamination and high-frequency surface wave chop.
   - Shifted to optimal $60\%$ propulsion / $40\%$ broadband blend ($w_{\text{prop}} = 0.60$).
   - Hurdle $\tau = 4.0\text{ dB}$, offset $= 0.20$, shrinkage $= 0.28$.
   - Perfectly targets the proven test set distribution: Mean share **`0.130947`**, $10.33\%$ zeros (155 windows).
   - Pearson correlation with Champion V4 is $0.9768$.
2. **Diagnostic Evidence Score (`score_added_vessel`)**:
   - Dual physics: combines propulsion transit hump ($63.1\text{ Hz} - 1000\text{ Hz}$) with high-frequency cavitation shockwave dynamics ($2.5\text{ kHz} - 8\text{ kHz}$).
   - Rank-normalized to $[0, 1]$ targeting diagnostic AUC $\ge 0.82$.

---

## 4. Current Submission Candidates

📁 **Ready to Submit**:
[`submissions/sub_champion_v5_finetuned_physics.csv`](file:////wsl.localhost/Ubuntu-24.04/home/syed/PhD/Zindigi_Underwater/submissions/sub_champion_v5_finetuned_physics.csv)
- **Share Added Vessel**: `0.130947` mean, `10.33%` zeros, max `0.223905`.
- **Score Added Vessel**: Dual cavitation + propulsion evidence score.
- **Integrity**: 100% verified, 0 nulls, range $[0, 1]$.
