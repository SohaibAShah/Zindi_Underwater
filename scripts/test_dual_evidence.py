import sys
sys.path.insert(0, ".")
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
from src.feats_vtuad import _q

ROOT = Path(__file__).resolve().parents[1]

print("Loading synth_s2.npz (50,000 windows)...")
d = np.load(ROOT / "data/processed/synth/synth_s2.npz", allow_pickle=False)
N = 50000
X = d["X"][:N].astype(np.float64)
y_true = d["y"][:N].astype(np.float64)
y_bin = (y_true > 0).astype(int)

E = 10.0 ** (X / 10.0)
present = np.isfinite(X).all(axis=2)

# 1. Low-frequency propulsion hump (bands 2-15)
min_E_prop = np.nansum(E[:, :, 2:16], axis=2)
min_E_clean = np.where(present, min_E_prop, np.nan)
bg_prop = _q(min_E_clean[:, :, None], 0.30, axis=1)[:, 0]
max_prop = np.nanmax(min_E_clean, axis=1)
hump_prop_db = 10.0 * np.log10(max_prop / (bg_prop + 1e-12) + 1e-12)

# 2. High-frequency cavitation dynamics (bands 20-24)
rng_high = np.nanmax(X[:, :, 20:25], axis=1) - np.nanmin(X[:, :, 20:25], axis=1)
cav_intensity = np.nanmean(rng_high, axis=1)

# Single features
auc_low = roc_auc_score(y_bin, hump_prop_db)
auc_high = roc_auc_score(y_bin, cav_intensity)
print(f"Low-frequency propulsion hump AUC : {auc_low:.4f}")
print(f"High-frequency cavitation range AUC: {auc_high:.4f}")

# Combined Dual Evidence: Propulsion x Cavitation
dual_evidence = np.maximum(0.0, hump_prop_db) * np.maximum(0.0, cav_intensity)
auc_dual = roc_auc_score(y_bin, dual_evidence)
print(f"Combined Dual Evidence AUC         : {auc_dual:.4f}")
