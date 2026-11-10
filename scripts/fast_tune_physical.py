import sys
sys.path.insert(0, ".")
import numpy as np
import pandas as pd
from sklearn.metrics import root_mean_squared_error, roc_auc_score
from scipy.stats import rankdata
from src.feats_vtuad import _q

print("Loading 100,000 windows from synth_s2.npz...", flush=True)
d = np.load("data/processed/synth/synth_s2.npz", allow_pickle=False)
N = 100000
X = d["X"][:N].astype(np.float64) # (N, 15, 25)
y_true = d["y"][:N].astype(np.float64) # (N,)
stations = d["station"][:N]
y_bin = (y_true > 0).astype(int)

E = 10 ** (X / 10)
present = np.isfinite(X).all(axis=2)
tot_E = np.nansum(E, axis=(1, 2))

SHIP_BANDS = slice(3, 16) # 63 Hz to 1000 Hz

# Precompute ship band co-movement once
Xc = X - np.nanmedian(X, axis=1, keepdims=True)
ship_env = np.nanmean(Xc[:, :, SHIP_BANDS], axis=2, keepdims=True)
num = np.nansum(Xc * ship_env, axis=1)
den = np.sqrt(np.nansum(Xc ** 2, axis=1) * np.nansum(ship_env ** 2, axis=1) + 1e-12)
corr = num / den
co_move = np.nanmean(corr[:, SHIP_BANDS], axis=1) # (N,)

min_E_ship = np.nansum(E[:, :, SHIP_BANDS], axis=2)
min_E_ship_clean = np.where(present, min_E_ship, np.nan)
min_E_ship_3d = min_E_ship_clean[:, :, None]
max_ship = np.nanmax(min_E_ship_clean, axis=1)

q_configs = {}
for q in [0.15, 0.20, 0.25, 0.30]:
    print(f"Precomputing q={q:.2f}...", flush=True)
    # Band background excess share
    E_bg = _q(E, q, axis=1)[:, None, :] # (N, 1, 25)
    E_add = np.maximum(0.0, E - E_bg)
    raw_share = np.nansum(E_add, axis=(1, 2)) / (tot_E + 1e-12)
    
    # Ship band hump ratio
    bg_ship = _q(min_E_ship_3d, q, axis=1)[:, 0]
    hump_ratio = max_ship / (bg_ship + 1e-12)
    hump_db = 10.0 * np.log10(hump_ratio + 1e-12)
    
    evidence = np.log10(np.maximum(1.0, hump_ratio)) * np.maximum(0.0, co_move)
    score_pred = (rankdata(evidence) - 1.0) / (len(evidence) - 1.0)
    
    q_configs[q] = {
        "raw_share": raw_share,
        "hump_db": hump_db,
        "score_pred": score_pred,
        "auc": roc_auc_score(y_bin, evidence)
    }

print("\n--- Instant Vectorized Grid Search ---", flush=True)
best_score = -999.0
best_params = None

for q in [0.15, 0.20, 0.25, 0.30]:
    raw_share = q_configs[q]["raw_share"]
    hump_db = q_configs[q]["hump_db"]
    auc = q_configs[q]["auc"]
    
    for tau in np.arange(2.0, 7.5, 0.5):
        hump_mask = hump_db >= tau
        
        for off in np.arange(0.05, 0.35, 0.05):
            for shrink in np.arange(0.30, 0.75, 0.05):
                ps = np.where(hump_mask, np.clip((raw_share - off) * shrink, 0.0, 1.0), 0.0)
                rmse = root_mean_squared_error(y_true, ps)
                score = 1.0 - rmse
                
                if score > best_score:
                    best_score = score
                    best_params = (q, tau, off, shrink, auc, rmse, np.mean(ps==0)*100, np.mean(ps))

q, tau, off, shrink, auc, rmse, zeros_pct, mean_pred = best_params
print("="*80, flush=True)
print(f"Optimal Parameters: q={q:.2f}, tau={tau:.1f} dB, offset={off:.2f}, shrink={shrink:.2f}", flush=True)
print(f"Overall Synthetic Score: {best_score:.5f} (RMSE: {rmse:.5f}) | AUC: {auc:.4f}", flush=True)
print(f"Zeros %: {zeros_pct:.1f}% | Predicted Mean Share: {mean_pred:.4f} (True: {y_true.mean():.4f})", flush=True)
print("="*80, flush=True)

# Leave-Station-Out Validation across all stations
raw_share = q_configs[q]["raw_share"]
hump_db = q_configs[q]["hump_db"]
score_pred = q_configs[q]["score_pred"]
ps = np.where(hump_db >= tau, np.clip((raw_share - off) * shrink, 0.0, 1.0), 0.0)

print("\n--- Leave-Station-Out Breakdown ---", flush=True)
unique_stations = np.unique(stations)
st_scores = []
for st in unique_stations:
    idx = stations == st
    s_rmse = root_mean_squared_error(y_true[idx], ps[idx])
    s_score = 1.0 - s_rmse
    s_auc = roc_auc_score(y_bin[idx], score_pred[idx])
    st_scores.append(s_score)
    print(f"  Station {st:20s} (N={np.sum(idx):5d}): AUC={s_auc:.4f}, RMSE={s_rmse:.4f}, Score={s_score:.4f}, Zeros={np.mean(ps[idx]==0)*100:.1f}%, Mean={ps[idx].mean():.4f}", flush=True)

print(f"\nMean Leave-Station-Out Score: {np.mean(st_scores):.5f}", flush=True)
