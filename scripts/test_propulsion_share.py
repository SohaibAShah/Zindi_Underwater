import sys
sys.path.insert(0, ".")
from pathlib import Path
import numpy as np
from sklearn.metrics import root_mean_squared_error, roc_auc_score
from src.feats_vtuad import _q

ROOT = Path(__file__).resolve().parents[1]

print("Loading 50,000 windows from synth_s2.npz...")
d = np.load(ROOT / "data/processed/synth/synth_s2.npz", allow_pickle=False)
N = 50000
X = d["X"][:N].astype(np.float64)
y_true = d["y"][:N].astype(np.float64)
stations = d["station"][:N]

E = 10.0 ** (X / 10.0)
present = np.isfinite(X).all(axis=2)

# Compare broadband excess vs propulsion band excess
PROP_BANDS = slice(2, 17) # 50 Hz to 1250 Hz

q = 0.30
E_bg = _q(E, q, axis=1)[:, None, :]
E_add = np.maximum(0.0, E - E_bg)

# 1. Broadband raw share
tot_E_bb = np.nansum(E, axis=(1, 2))
raw_share_bb = np.nansum(E_add, axis=(1, 2)) / (tot_E_bb + 1e-12)

# 2. Propulsion-weighted raw share (giving higher weight to vessel machinery bands)
tot_E_prop = np.nansum(E[:, :, PROP_BANDS], axis=(1, 2))
raw_share_prop = np.nansum(E_add[:, :, PROP_BANDS], axis=(1, 2)) / (tot_E_prop + 1e-12)

# Propulsion band hump
min_E_prop = np.nansum(E[:, :, PROP_BANDS], axis=2)
min_E_prop_clean = np.where(present, min_E_prop, np.nan)
min_E_prop_3d = min_E_prop_clean[:, :, None]

bg_prop = _q(min_E_prop_3d, q, axis=1)[:, 0]
max_prop = np.nanmax(min_E_prop_clean, axis=1)
hump_prop = max_prop / (bg_prop + 1e-12)
hump_db = 10.0 * np.log10(hump_prop + 1e-12)

# Test broadband vs propulsion-weighted estimator
pred_bb = np.where(hump_db >= 4.5, np.clip((raw_share_bb - 0.20) * 0.30, 0.0, 1.0), 0.0)
score_bb = 1.0 - root_mean_squared_error(y_true, pred_bb)

pred_prop = np.where(hump_db >= 4.5, np.clip((raw_share_prop - 0.20) * 0.30, 0.0, 1.0), 0.0)
score_prop = 1.0 - root_mean_squared_error(y_true, pred_prop)

# Blend of broadband and propulsion
raw_share_blend = 0.5 * raw_share_bb + 0.5 * raw_share_prop
pred_blend = np.where(hump_db >= 4.5, np.clip((raw_share_blend - 0.20) * 0.30, 0.0, 1.0), 0.0)
score_blend = 1.0 - root_mean_squared_error(y_true, pred_blend)

print(f"Broadband Physical Estimator Score      : {score_bb:.5f} (RMSE: {1.0 - score_bb:.5f})")
print(f"Propulsion-only Physical Estimator Score : {score_prop:.5f} (RMSE: {1.0 - score_prop:.5f})")
print(f"50/50 Blend Estimator Score              : {score_blend:.5f} (RMSE: {1.0 - score_blend:.5f})")
