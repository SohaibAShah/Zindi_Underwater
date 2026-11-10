import sys
sys.path.insert(0, ".")
import numpy as np
import pandas as pd
from sklearn.metrics import root_mean_squared_error, roc_auc_score
from src.feats_vtuad import _q, LOW, MID, HIGH

print("Loading synth_s2.npz...")
d = np.load("data/processed/synth/synth_s2.npz", allow_pickle=False)
X = d["X"].astype(np.float64) # (N, 15, 25)
y_true = d["y"].astype(np.float64) # (N,)
stations = d["station"]
y_bin = (y_true > 0).astype(int)

N = len(y_true)
print(f"Loaded {N} windows: {np.mean(y_bin == 0)*100:.1f}% zeros, mean y_true: {np.mean(y_true):.4f}")

# Convert to linear energy
E = 10 ** (X / 10)
present = np.isfinite(X).all(axis=2) # (N, 15)
tot_E = np.nansum(E, axis=(1, 2))

# Vectorized minute energies
min_E_broadband = np.nansum(E, axis=2) # (N, 15)
min_E_broadband_3d = min_E_broadband[:, :, None] # (N, 15, 1)

min_E_low = np.nansum(E[:, :, LOW], axis=2)[:, :, None] # (N, 15, 1)

print("\n--- 1. Evaluating Hump Detection Metrics for Presence AUC ---")
# Let's test different background quantiles for detecting vessel presence
for q in [0.10, 0.15, 0.20, 0.25, 0.30]:
    # Broadband hump ratio
    bg_bb = _q(min_E_broadband_3d, q, axis=1)[:, 0] # (N,)
    max_bb = np.nanmax(min_E_broadband, axis=1) # (N,)
    hump_bb = max_bb / (bg_bb + 1e-12)
    auc_bb = roc_auc_score(y_bin, hump_bb)
    
    # Low-band hump ratio (vessels radiate strongly in low frequencies 31.6 - 251 Hz)
    bg_low = _q(min_E_low, q, axis=1)[:, 0]
    max_low = np.nanmax(min_E_low[:, :, 0], axis=1)
    hump_low = max_low / (bg_low + 1e-12)
    auc_low = roc_auc_score(y_bin, hump_low)
    
    # Top-2 minute mean vs background (CPA passage usually spans 2-4 minutes)
    srt_bb = np.sort(np.where(np.isnan(min_E_broadband), -np.inf, min_E_broadband), axis=1)
    top2_bb = (srt_bb[:, -1] + srt_bb[:, -2]) / 2.0
    hump_top2 = top2_bb / (bg_bb + 1e-12)
    auc_top2 = roc_auc_score(y_bin, hump_top2)
    
    print(f"q={q:.2f} | Max/BG AUC: {auc_bb:.4f} | LowBand Max/BG AUC: {auc_low:.4f} | Top2/BG AUC: {auc_top2:.4f}")

# 2. Optimal Quantile q for Raw Excess Share Estimation
print("\n--- 2. Evaluating Quantile q for Physical Excess Share (on true positive windows y > 0) ---")
pos_idx = y_bin == 1
for q in [0.05, 0.10, 0.15, 0.20, 0.25, 0.30, 0.35]:
    E_bg = _q(E, q, axis=1)[:, None, :] # (N, 1, 25)
    E_add = np.maximum(0.0, E - E_bg)
    raw_share = np.nansum(E_add, axis=(1, 2)) / tot_E
    
    rmse_pos = root_mean_squared_error(y_true[pos_idx], raw_share[pos_idx])
    corr_pos = np.corrcoef(y_true[pos_idx], raw_share[pos_idx])[0, 1]
    mean_pos = np.mean(raw_share[pos_idx])
    mean_zero = np.mean(raw_share[~pos_idx])
    print(f"q={q:.2f} | Pos RMSE: {rmse_pos:.4f} | Pos Corr: {corr_pos:.4f} | Pos Mean: {mean_pos:.4f} (True: {y_true[pos_idx].mean():.4f}) | Empty Windows Mean: {mean_zero:.4f}")
