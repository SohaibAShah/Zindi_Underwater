import sys
sys.path.insert(0, ".")
from pathlib import Path
import numpy as np
from sklearn.metrics import root_mean_squared_error, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]

print("Loading 20,000 synthetic windows from synth_s2.npz...")
d = np.load(ROOT / "data/processed/synth/synth_s2.npz", allow_pickle=False)
N = 20000
X = d["X"][:N].astype(np.float64) # (N, 15, 25)
y_true = d["y"][:N].astype(np.float64)
stations = d["station"][:N]
y_bin = (y_true > 0).astype(int)

E = 10.0 ** (X / 10.0) # (N, 15, 25)
present = np.isfinite(X).all(axis=2) # (N, 15)
tot_E = np.nansum(E, axis=(1, 2)) # (N,)

print(f"True share mean: {y_true.mean():.4f}, true zero %: {(y_true == 0).mean() * 100:.1f}%")

# Let's inspect minute-level propulsion energy profile across the 15 minutes
PROP_BANDS = slice(2, 17) # 50 Hz to 1250 Hz
E_prop = np.nansum(E[:, :, PROP_BANDS], axis=2) # (N, 15)

# For each window, find the minute with maximum propulsion energy
cpa_m = np.nanargmax(E_prop, axis=1) # (N,)

# Measure the background from the minutes farthest from CPA
# For instance, if CPA is at minute m, the background is best estimated from minutes |k - m| >= 3
pred_shares = []
detected_flags = []

for i in range(N):
    m_peak = cpa_m[i]
    # Minutes far from peak (at least 3 minutes away)
    minutes_all = np.arange(15)
    far_mask = (np.abs(minutes_all - m_peak) >= 3) & present[i]
    
    # If not enough far minutes, take the lowest 5 minutes
    if far_mask.sum() < 4:
        far_mask = np.argsort(E_prop[i])[:5]
    
    # Background spectrum from these quiet minutes (median across quiet minutes)
    E_bg_quiet = np.nanmedian(E[i, far_mask, :], axis=0) # (25,)
    
    # Transit minutes: minutes close to peak (|k - m| <= 2) where energy exceeds background
    transit_mask = (np.abs(minutes_all - m_peak) <= 2) & present[i]
    
    # Measure peak-to-background ratio in propulsion bands
    bg_prop_val = np.nanmedian(E_prop[i, far_mask])
    peak_ratio = E_prop[i, m_peak] / (bg_prop_val + 1e-12)
    peak_snr_db = 10.0 * np.log10(peak_ratio + 1e-12)
    
    # Also check temporal shape: does energy drop monotonically away from peak?
    # In a real CPA transit: E(peak) > E(peak-1) > E(peak-2) and E(peak) > E(peak+1) > E(peak+2)
    
    if peak_snr_db < 4.0: # Hurdle
        pred_shares.append(0.0)
        detected_flags.append(peak_snr_db)
    else:
        # Excess energy ONLY in the transit minutes
        E_excess = np.maximum(0.0, E[i, transit_mask, :] - E_bg_quiet[None, :])
        added_sum = np.nansum(E_excess)
        pred_shares.append(added_sum / (tot_E[i] + 1e-12))
        detected_flags.append(peak_snr_db)

pred_shares = np.array(pred_shares)
detected_flags = np.array(detected_flags)

# Evaluate raw physical CPA share without any shrinkage:
score_raw = 1.0 - root_mean_squared_error(y_true, pred_shares)
auc_snr = roc_auc_score(y_bin, detected_flags)

print(f"\n--- Raw CPA Transient Estimator (Zero Shrinkage) ---")
print(f"Leaderboard Score (1 - RMSE): {score_raw:.5f} (RMSE: {1.0 - score_raw:.5f})")
print(f"Presence Detection AUC      : {auc_snr:.5f}")
print(f"Pred Mean: {pred_shares.mean():.4f}, Pred Zeros: {(pred_shares == 0).mean() * 100:.1f}%")
print(f"Correlation with True Target: {np.corrcoef(y_true, pred_shares)[0, 1]:.5f}")
