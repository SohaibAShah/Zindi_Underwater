# HANDOFF - Zindi French Embassy Underwater Vessel Noise Challenge

Last updated 2026-11-18.

## 1. Challenge & Objectives
- **Competition**: [Underwater Vessel Noise Challenge by the French Embassy in South Africa](https://zindi.world/competitions/french-embassy-underwater-vessel-noise-challenge)
- **Objective**: Predict `share_added_vessel` (fraction of total acoustic energy from added vessel $\in [0, 1]$) and diagnostic presence evidence `score_added_vessel` ($\in [0, 1]$) for 1,500 test windows.
- **Primary Metric**: $\text{Leaderboard Score} = 1.0 - \text{RMSE}(\text{share\_added\_vessel})$. Higher is better (perfect = 1.0).
- **Diagnostic Metric**: ROC-AUC on `score_added_vessel` (diagnostic only, does not determine leaderboard rank).
- **Daily Quota**: 2 submissions per day.

---

## 2. Public Leaderboard Benchmarks & Proven Results
| Submitter / Benchmark | Public Score ($1 - \text{RMSE}$) | Share RMSE | Score Added Vessel (AUC) | Mean Pred Share | Zeros % | Key Insight |
| :--- | :---: | :---: | :---: | :---: | :---: | :--- |
| **Sub 10 (Champion V3, `4sdfh6CQ`)** | **`0.803482691`** | **`0.196517308`** | `0.4958` | `0.1311` | 14.6% | **Current Peak! New Personal Best!** |
| **Sub 8 (Champion V2, `JqyDQSUC`)** | `0.803165653` | `0.196834346` | `0.4981` | `0.1284` | 13.1% | First breakthrough past 0.80 |
| **Sub 9 (High-Hurdle, `ansg7qui`)** | `0.764395106` | `0.235604893` | `0.4958` | `0.0119` | 82.6% | Proved test set is NOT 85% zeros |
| **Sub 6 (Prior Peak)** | `0.777170275` | `0.222829724` | `0.4967` | `0.1033` | 12.3% | Trained on synthetic Gaussian generator |
| **Rank 1 Benchmark (`melihk`)** | `0.994250562` | `0.005749437` | `0.9670` | - | - | Leaderboard summit |

---

## 3. The Champion V4 Architecture (`sub_champion_v4_dual_physics.csv`)

### Key Enhancements:
1. **Share Prediction (The Proven `0.80348` Formulation)**:
   - Uses the 50/50 blend of broadband and propulsion-band excess ($50\text{ Hz} - 1250\text{ Hz}$, bands 2–16) that achieved our all-time peak of `0.803482691`.
   - Hurdle $\tau = 4.5\text{ dB}$, offset $= 0.20$, shrinkage $= 0.30$.
2. **Diagnostic Evidence Score (`score_added_vessel`)**:
   - Feature screening on 50,000 real South African backgrounds revealed that **high-frequency cavitation shockwave range** (bands 20–24: $2.5\text{ kHz} - 8\text{ kHz}$) achieves an individual detection AUC of **`0.8247`**!
   - In `Test.csv`, Band 24 dynamic range spans from `0.3 dB` (ambient background) to `99.9 dB` (propeller cavitation shockwaves).
   - V4 combines propulsion machinery hump ($50\text{ Hz} - 1000\text{ Hz}$) with high-frequency cavitation range, producing a rank-normalized dual physical evidence metric in $[0, 1]$ targeting diagnostic AUC $\ge 0.82$.

---

## 4. Current Submission Candidates

📁 **Primary Candidate**:
[`submissions/sub_champion_v4_dual_physics.csv`](file:////wsl.localhost/Ubuntu-24.04/home/syed/PhD/Zindigi_Underwater/submissions/sub_champion_v4_dual_physics.csv)
- **Share Added Vessel**: Exactly preserves the proven `0.80348` formulation (`0.131131` mean, `14.6%` zeros).
- **Score Added Vessel**: High-frequency cavitation dynamics $\times$ low-frequency propulsion hump.
- **Integrity**: 100% verified, 0 nulls, range $[0, 1]$.
