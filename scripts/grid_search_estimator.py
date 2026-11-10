import sys
sys.path.insert(0, ".")
import numpy as np
import pandas as pd
from sklearn.metrics import root_mean_squared_error, roc_auc_score
from src.feats_vtuad import _q

print("Loading synth_s2.npz...")
d = np.load("data/processed/synth/synth_s2.npz", allow_pickle=False)
X = d["X"].astype(np.float64) # (N, 15, 25)
y_true = d["y"].astype(np.float64) # (N,)
stations = d["station"]
y_bin = (y_true > 0).astype(int)
N = len(y_true)

E = 10 ** (X / 10)
present = np.isfinite(X).all(axis=2)
tot_E = np.nansum(E, axis=(1, 2))

min_E = np.nansum(E, axis=2)
min_E_clean = np.where(present, min_E, np.nan)
min_E_3d = min_E_clean[:, :, None]

# Precompute background and hump for several q values
q_vals = [0.15, 0.20, 0.25, 0.30]
precomp = {}

for q in q_vals:
    # Band background
    E_bg = _q(E, q, axis=1)[:, None, :] # (N, 1, 25)
    E_add = np.maximum(0.0, E - E_bg)
    raw_share = np.nansum(E_add, axis=(1, 2)) / (tot_E + 1e-12)
    
    # Minute background and hump ratio
    bg_min = _q(min_E_3d, q, axis=1)[:, 0]
    max_min = np.nanmax(min_E_clean, axis=1)
    hump_ratio = max_min / (bg_min + 1e-12)
    hump_db = 10.0 * np.log10(hump_ratio + 1e-12)
    
    auc = roc_auc_score(y_bin, hump_db)
    precomp[q] = {
        "raw_share": raw_share,
        "hump_db": hump_db,
        "auc": auc
    }
    print(f"Precomputed q={q:.2f}: Detection AUC = {auc:.4f}")

# Grid search on synthetic set
print("\n--- Grid Search: q, hump_thresh_db, offset, shrinkage ---")
best_score = -999.0
best_params = None

results = []
for q in q_vals:
    raw_share = precomp[q]["raw_share"]
    hump_db = precomp[q]["hump_db"]
    auc = precomp[q]["auc"]
    
    for thresh in [3.0, 4.0, 5.0, 6.0, 7.0, 8.0]:
        hump_mask = hump_db >= thresh
        
        for offset in [0.0, 0.10, 0.20, 0.30, 0.40]:
            for shrinkage in [0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 1.0]:
                pred = np.where(hump_mask, np.clip((raw_share - offset) * shrinkage, 0.0, 1.0), 0.0)
                rmse = root_mean_squared_error(y_true, pred)
                score = 1.0 - rmse
                
                if score > best_score:
                    best_score = score
                    best_params = (q, thresh, offset, shrinkage)
                    print(f"New Best: q={q:.2f}, thresh={thresh:.1f} dB, offset={offset:.2f}, shrink={shrinkage:.2f} -> RMSE={rmse:.4f}, Score={score:.4f}, Mean={pred.mean():.4f}, Zeros={np.mean(pred==0)*100:.1f}%")

print("\n" + "="*70)
print(f"Optimal Parameters: q={best_params[0]}, thresh={best_params[1]} dB, offset={best_params[2]}, shrink={best_params[3]}")
print(f"Best Synthetic Score: {best_score:.4f} (RMSE: {1.0 - best_score:.4f})")
print("="*70)

# Leave-station-out validation with best parameters
q, thresh, offset, shrinkage = best_params
raw_share = precomp[q]["raw_share"]
hump_db = precomp[q]["hump_db"]
pred_all = np.where(hump_db >= thresh, np.clip((raw_share - offset) * shrinkage, 0.0, 1.0), 0.0)

print("\n--- Leave-Station-Out Validation ---")
unique_stations = np.unique(stations)
st_scores = []
for st in unique_stations:
    idx = stations == st
    st_rmse = root_mean_squared_error(y_true[idx], pred_all[idx])
    st_score = 1.0 - st_rmse
    st_auc = roc_auc_score(y_bin[idx], hump_db[idx])
    st_scores.append(st_score)
    print(f"  Station {st:20s} (N={np.sum(idx):5d}): AUC={st_auc:.4f}, RMSE={st_rmse:.4f}, Score={st_score:.4f}, Zeros={np.mean(pred_all[idx]==0)*100:.1f}%, Mean={pred_all[idx].mean():.4f}")

print(f"\nAverage Station Score: {np.mean(st_scores):.4f}")
