import sys
sys.path.insert(0, ".")
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from src.feats_vtuad import _q, LOW, MID, HIGH

print("Loading synth_s2.npz...")
d = np.load("data/processed/synth/synth_s2.npz", allow_pickle=False)
X = d["X"][:50000].astype(np.float64) # (N, 15, 25)
y_true = d["y"][:50000].astype(np.float64)
y_bin = (y_true > 0).astype(int)

E = 10 ** (X / 10)
present = np.isfinite(X).all(axis=2)

# Compute several detection metrics:
# 1. Broadband hump ratio
min_E_bb = np.nansum(E, axis=2)
min_E_clean = np.where(present, min_E_bb, np.nan)
min_E_3d = min_E_clean[:, :, None]

bg_p25 = _q(min_E_3d, 0.25, axis=1)[:, 0]
max_bb = np.nanmax(min_E_clean, axis=1)
hump_bb = max_bb / (bg_p25 + 1e-12)

# 2. Ship Propulsion Bands (bands 3-15: ~63 Hz to ~1000 Hz)
SHIP_BANDS = slice(3, 16)
min_E_ship = np.nansum(E[:, :, SHIP_BANDS], axis=2)
min_E_ship_clean = np.where(present, min_E_ship, np.nan)
min_E_ship_3d = min_E_ship_clean[:, :, None]

bg_ship = _q(min_E_ship_3d, 0.25, axis=1)[:, 0]
max_ship = np.nanmax(min_E_ship_clean, axis=1)
hump_ship = max_ship / (bg_ship + 1e-12)

# 3. Excess Energy Concentration (how much of the excess energy is concentrated in top 3 minutes?)
E_bg = _q(E, 0.25, axis=1)[:, None, :]
E_add = np.maximum(0.0, E - E_bg)
min_add = np.nansum(E_add, axis=2) # (N, 15) excess per minute
tot_add = np.nansum(min_add, axis=1) + 1e-12
srt_add = np.sort(np.where(np.isnan(min_add), -np.inf, min_add), axis=1)
top3_frac = (srt_add[:, -1] + srt_add[:, -2] + srt_add[:, -3]) / tot_add

# 4. Temporal Smoothness / Convexity of the excess
# A ship hump rises and falls smoothly: diff should have low high-frequency noise
diff1 = np.diff(np.where(np.isnan(min_add), 0, min_add), axis=1)
diff_var = np.var(diff1, axis=1) / (np.var(min_add, axis=1) + 1e-12)

# 5. Co-movement of bands with ship propulsion band
Xc = X - np.nanmedian(X, axis=1, keepdims=True)
ship_env = np.nanmean(Xc[:, :, SHIP_BANDS], axis=2, keepdims=True)
num = np.nansum(Xc * ship_env, axis=1)
den = np.sqrt(np.nansum(Xc ** 2, axis=1) * np.nansum(ship_env ** 2, axis=1) + 1e-12)
corr = num / den
mean_corr = np.nanmean(corr[:, SHIP_BANDS], axis=1)

print("\n--- Detection ROC-AUC Comparison ---")
print(f"Broadband Hump Ratio      : AUC = {roc_auc_score(y_bin, hump_bb):.4f}")
print(f"Ship Bands (63-1000Hz)    : AUC = {roc_auc_score(y_bin, hump_ship):.4f}")
print(f"Top 3 Minute Excess Frac  : AUC = {roc_auc_score(y_bin, top3_frac):.4f}")
print(f"Ship Bands Co-movement    : AUC = {roc_auc_score(y_bin, mean_corr):.4f}")

# What if we combine hump_ship and mean_corr?
comb1 = np.log10(hump_ship + 1) * mean_corr
print(f"Combined Hump x Co-move   : AUC = {roc_auc_score(y_bin, comb1):.4f}")

# Look at detection AUC on windows with true share > 5% (clearly non-submerged)
not_tiny = (y_true == 0) | (y_true >= 0.05)
print("\n--- Detection ROC-AUC on Windows with Share >= 5% (eliminating inaudible additions) ---")
print(f"Broadband Hump Ratio      : AUC = {roc_auc_score(y_bin[not_tiny], hump_bb[not_tiny]):.4f}")
print(f"Ship Bands Hump Ratio     : AUC = {roc_auc_score(y_bin[not_tiny], hump_ship[not_tiny]):.4f}")
print(f"Combined Hump x Co-move   : AUC = {roc_auc_score(y_bin[not_tiny], comb1[not_tiny]):.4f}")

not_tiny10 = (y_true == 0) | (y_true >= 0.10)
print("\n--- Detection ROC-AUC on Windows with Share >= 10% ---")
print(f"Ship Bands Hump Ratio     : AUC = {roc_auc_score(y_bin[not_tiny10], hump_ship[not_tiny10]):.4f}")
print(f"Combined Hump x Co-move   : AUC = {roc_auc_score(y_bin[not_tiny10], comb1[not_tiny10]):.4f}")
