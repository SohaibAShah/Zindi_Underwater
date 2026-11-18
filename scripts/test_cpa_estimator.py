import sys
sys.path.insert(0, ".")
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.optimize import curve_fit
from sklearn.metrics import root_mean_squared_error, roc_auc_score

ROOT = Path(__file__).resolve().parents[1]

print("Loading 2,000 windows from synth_s2.npz...")
d = np.load(ROOT / "data/processed/synth/synth_s2.npz", allow_pickle=False)
N = 2000
X = d["X"][:N].astype(np.float64) # (N, 15, 25)
y_true = d["y"][:N].astype(np.float64) # (N,)
y_bin = (y_true > 0).astype(int)

E = 10.0 ** (X / 10.0) # (N, 15, 25)
present = np.isfinite(X).all(axis=2)

# Total broadband energy per minute
E_min = np.nansum(E, axis=2) # (N, 15)
tot_E = np.nansum(E, axis=(1, 2))

# Lorentzian CPA model: y(t) = bg + A / (1 + ((t - t0)/w)**2)
def cpa_model(t, bg, A, t0, w):
    return bg + A / (1.0 + ((t - t0) / (w + 1e-4)) ** 2)

t_axis = np.arange(15, dtype=np.float64)

shares_pred = np.zeros(N)
evidences = np.zeros(N)

for i in range(N):
    y_m = E_min[i]
    pres = present[i]
    if pres.sum() < 10:
        continue
    
    t_valid = t_axis[pres]
    y_valid = y_m[pres]
    
    bg_init = np.percentile(y_valid, 25)
    max_idx = np.argmax(y_valid)
    t0_init = t_valid[max_idx]
    A_init = max(0.0, y_valid[max_idx] - bg_init)
    
    try:
        popt, _ = curve_fit(
            cpa_model, t_valid, y_valid,
            p0=[bg_init, A_init, t0_init, 2.0],
            bounds=([0.0, 0.0, -2.0, 0.5], [np.inf, np.inf, 16.0, 8.0]),
            maxfev=300
        )
        bg_fit, A_fit, t0_fit, w_fit = popt
        
        # Fitted vessel energy profile across minutes
        vessel_profile = A_fit / (1.0 + ((t_valid - t0_fit) / (w_fit + 1e-4)) ** 2)
        hump_ratio = A_fit / (bg_fit + 1e-12)
        
        # If hump is significant, estimate share
        if hump_ratio >= 0.5: # 1.8 dB peak-over-bg
            # Fraction of broadband energy from vessel
            est_vessel_tot = np.sum(vessel_profile)
            shares_pred[i] = min(1.0, est_vessel_tot / np.sum(y_valid))
            evidences[i] = hump_ratio
        else:
            shares_pred[i] = 0.0
            evidences[i] = hump_ratio
    except Exception:
        shares_pred[i] = 0.0
        evidences[i] = 0.0

rmse = root_mean_squared_error(y_true, shares_pred)
auc = roc_auc_score(y_bin, evidences)
print(f"CPA Physical Estimator Score: {1.0 - rmse:.5f} (RMSE: {rmse:.5f}) | AUC: {auc:.4f}")
print(f"True share mean: {y_true.mean():.4f} | Pred share mean: {shares_pred.mean():.4f} | Zeros: {(shares_pred==0).mean()*100:.1f}%")
