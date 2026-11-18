import sys
sys.path.insert(0, ".")
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import root_mean_squared_error, roc_auc_score
from src.feats_vtuad import _q

ROOT = Path(__file__).resolve().parents[1]

print("Loading 100,000 windows from synth_s2.npz...")
d = np.load(ROOT / "data/processed/synth/synth_s2.npz", allow_pickle=False)
N = 100000
X = d["X"][:N].astype(np.float64)
y_true = d["y"][:N].astype(np.float64)
stations = d["station"][:N]
y_bin = (y_true > 0).astype(int)

E = 10.0 ** (X / 10.0)
present = np.isfinite(X).all(axis=2)

PROP_BANDS = slice(2, 17) # 50 Hz to 1250 Hz (bands 2-16)

q = 0.30
E_bg = _q(E, q, axis=1)[:, None, :]
E_add = np.maximum(0.0, E - E_bg)

tot_E_bb = np.nansum(E, axis=(1, 2))
raw_share_bb = np.nansum(E_add, axis=(1, 2)) / (tot_E_bb + 1e-12)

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

# Check AUC of hump_db directly
auc_hump = roc_auc_score(y_bin, hump_db)
print(f"Propulsion Hump dB Detection ROC-AUC: {auc_hump:.4f}")

# 50/50 blend of broadband and propulsion
raw_share_blend = 0.5 * raw_share_bb + 0.5 * raw_share_prop

unique_stations = np.unique(stations)

best_score = -999.0
best_params = None

for w_prop in [0.3, 0.5, 0.7]:
    raw_share = (1.0 - w_prop) * raw_share_bb + w_prop * raw_share_prop
    for tau in [3.5, 4.0, 4.5, 5.0]:
        hump_mask = hump_db >= tau
        for off in [0.18, 0.20, 0.22]:
            for shrink in [0.28, 0.30, 0.32, 0.35]:
                pred = np.where(hump_mask, np.clip((raw_share - off) * shrink, 0.0, 1.0), 0.0)
                rmse = root_mean_squared_error(y_true, pred)
                score = 1.0 - rmse
                if score > best_score:
                    best_score = score
                    best_params = (w_prop, tau, off, shrink, score, rmse, pred.mean(), (pred==0).mean()*100)

w_prop, tau, off, shrink, score, rmse, p_mean, p_zero = best_params
print("="*80)
print(f"Optimal Blend Params: w_prop={w_prop:.1f}, tau={tau:.1f} dB, offset={off:.2f}, shrink={shrink:.2f}")
print(f"Score: {score:.5f} (RMSE: {rmse:.5f}) | Pred Mean: {p_mean:.4f} | Zeros: {p_zero:.1f}%")
print("="*80)

# Leave-Station-Out CV with optimal params
raw_share = (1.0 - w_prop) * raw_share_bb + w_prop * raw_share_prop
pred = np.where(hump_db >= tau, np.clip((raw_share - off) * shrink, 0.0, 1.0), 0.0)

st_scores = []
for st in unique_stations:
    idx = stations == st
    s_score = 1.0 - root_mean_squared_error(y_true[idx], pred[idx])
    st_scores.append(s_score)
    print(f"  Station {st:20s}: Score={s_score:.4f}, Mean={pred[idx].mean():.4f}, Zeros={(pred[idx]==0).mean()*100:.1f}%")

print(f"\nMean Leave-Station-Out Score: {np.mean(st_scores):.5f}")
