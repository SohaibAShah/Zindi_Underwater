import numpy as np
import pandas as pd
from sklearn.metrics import root_mean_squared_error, roc_auc_score
from scipy.stats import spearmanr, pearsonr

# 1. Load a subset of synth_s2.npz
print("Loading synth_s2.npz...")
d = np.load("data/processed/synth/synth_s2.npz", allow_pickle=False)
N = 25000
X = d["X"][:N].astype(np.float64) # (N, 15, 25) dB
y_true = d["y"][:N].astype(np.float64)
stations = d["station"][:N]
y_bin = (y_true > 0).astype(int)

print(f"Loaded {N} windows: {np.mean(y_bin == 0)*100:.1f}% zeros, mean y_true: {np.mean(y_true):.4f}")

# 2. Formulate the Label-Free Physical Estimator
# E = 10^(X/10), NaN minutes stay NaN
E = 10 ** (X / 10)
present = np.isfinite(X).all(axis=2) # (N, 15) boolean mask of complete minutes

def evaluate_estimator(q_bg=0.20, hump_metric="ratio", hump_thresh=2.0, shrinkage=1.0, offset=0.0):
    # a. Compute window's own background per band
    # For each window, compute quantile along minute axis (1) ignoring NaNs
    E_bg = np.zeros((N, 1, 25))
    for i in range(N):
        valid_E = E[i, present[i]] # (T_valid, 25)
        # quantile per band
        E_bg[i, 0] = np.quantile(valid_E, q_bg, axis=0)
    
    # b. Added energy per cell
    E_add = np.maximum(0.0, E - E_bg)
    
    # c. Raw excess share
    tot_E = np.nansum(E, axis=(1, 2))
    add_E = np.nansum(E_add, axis=(1, 2))
    raw_share = add_E / (tot_E + 1e-12)
    
    # d. Broadband hump metric
    # Total energy per minute:
    minute_E = np.nansum(E, axis=2) # (N, 15)
    minute_E_clean = np.where(present, minute_E, np.nan)
    
    minute_max = np.nanmax(minute_E_clean, axis=1) # (N,)
    minute_bg = np.zeros(N)
    for i in range(N):
        valid_min = minute_E_clean[i, present[i]]
        minute_bg[i] = np.quantile(valid_min, q_bg)
    
    hump_ratio = minute_max / (minute_bg + 1e-12) # linear peak / floor ratio
    hump_db = 10.0 * np.log10(hump_ratio + 1e-12) # dB contrast
    
    auc = roc_auc_score(y_bin, hump_ratio)
    
    # e. Hurdle: if hump is below threshold, share = 0
    pred_share = np.where(hump_ratio < hump_thresh, 0.0, raw_share)
    # Apply offset and shrinkage if above threshold
    if offset > 0 or shrinkage != 1.0:
        pred_share = np.where(pred_share > 0, np.clip((pred_share - offset) * shrinkage, 0.0, 1.0), 0.0)
    
    rmse = root_mean_squared_error(y_true, pred_share)
    score = 1.0 - rmse
    zeros_pct = np.mean(pred_share == 0.0) * 100
    mean_pred = np.mean(pred_share)
    
    return {
        "auc": auc,
        "rmse": rmse,
        "score": score,
        "zeros_pct": zeros_pct,
        "mean_pred": mean_pred,
        "hump_ratio": hump_ratio,
        "raw_share": raw_share
    }

print("\n--- Sweeping Quantile q_bg on Raw Excess Share (No Hurdle) ---")
for q in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35]:
    res = evaluate_estimator(q_bg=q, hump_thresh=0.0)
    print(f"q={q:0.2f} | AUC={res['auc']:.4f} | Raw RMSE={res['rmse']:.4f} | Score={res['score']:.4f} | Mean={res['mean_pred']:.4f}")
