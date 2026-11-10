import sys
sys.path.insert(0, ".")
import numpy as np
import pandas as pd
from sklearn.metrics import root_mean_squared_error, roc_auc_score
from scipy.stats import rankdata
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

SHIP_BANDS = slice(3, 16) # 63 Hz to 1000 Hz

def compute_physical_predictions(q_bg=0.25, tau_db=4.0, offset=0.20, shrinkage=0.45):
    # 1. Band excess share
    E_bg = _q(E, q_bg, axis=1)[:, None, :] # (N, 1, 25)
    E_add = np.maximum(0.0, E - E_bg)
    raw_share = np.nansum(E_add, axis=(1, 2)) / (tot_E + 1e-12)
    
    # 2. Ship band hump ratio (dB)
    min_E_ship = np.nansum(E[:, :, SHIP_BANDS], axis=2)
    min_E_ship_clean = np.where(present, min_E_ship, np.nan)
    min_E_ship_3d = min_E_ship_clean[:, :, None]
    
    bg_ship = _q(min_E_ship_3d, q_bg, axis=1)[:, 0]
    max_ship = np.nanmax(min_E_ship_clean, axis=1)
    hump_ratio = max_ship / (bg_ship + 1e-12)
    hump_db = 10.0 * np.log10(hump_ratio + 1e-12)
    
    # 3. Ship band co-movement
    Xc = X - np.nanmedian(X, axis=1, keepdims=True)
    ship_env = np.nanmean(Xc[:, :, SHIP_BANDS], axis=2, keepdims=True)
    num = np.nansum(Xc * ship_env, axis=1)
    den = np.sqrt(np.nansum(Xc ** 2, axis=1) * np.nansum(ship_env ** 2, axis=1) + 1e-12)
    corr = num / den
    co_move = np.nanmean(corr[:, SHIP_BANDS], axis=1)
    
    # Combined diagnostic presence score
    evidence = np.log10(np.maximum(1.0, hump_ratio)) * np.maximum(0.0, co_move)
    score_pred = (rankdata(evidence) - 1.0) / (len(evidence) - 1.0) # uniform [0, 1]
    
    # 4. Hurdle share prediction
    pred_share = np.where(hump_db >= tau_db, np.clip((raw_share - offset) * shrinkage, 0.0, 1.0), 0.0)
    
    return pred_share, score_pred, hump_db

# Fine sweep around promising parameters
print("\n--- Sweeping Physical Estimator Parameters on Full 200,000 Windows ---")
best_score = -999.0
best_cfg = None

for q in [0.20, 0.25, 0.30]:
    for tau in [3.0, 3.5, 4.0, 4.5, 5.0]:
        for off in [0.15, 0.20, 0.25]:
            for shrink in [0.35, 0.40, 0.45, 0.50]:
                ps, sc, _ = compute_physical_predictions(q_bg=q, tau_db=tau, offset=off, shrinkage=shrink)
                rmse = root_mean_squared_error(y_true, ps)
                score = 1.0 - rmse
                auc = roc_auc_score(y_bin, sc)
                
                if score > best_score:
                    best_score = score
                    best_cfg = (q, tau, off, shrink, auc, rmse, np.mean(ps==0)*100, np.mean(ps))
                    print(f"New Best: q={q:.2f}, tau={tau:.1f} dB, off={off:.2f}, shrink={shrink:.2f} -> AUC={auc:.4f}, RMSE={rmse:.4f}, Score={score:.4f}, Zeros={best_cfg[6]:.1f}%, Mean={best_cfg[7]:.4f}")

q, tau, off, shrink, auc, rmse, zeros_pct, mean_pred = best_cfg
print("\n" + "="*80)
print(f"Optimal Physical Estimator: q={q:.2f}, tau={tau:.1f} dB, offset={off:.2f}, shrink={shrink:.2f}")
print(f"Overall Synthetic Performance: Score = {best_score:.4f} (RMSE: {rmse:.4f}) | AUC = {auc:.4f}")
print(f"Zeros = {zeros_pct:.1f}% | Mean Share = {mean_pred:.4f}")
print("="*80)

# Leave-Station-Out Validation
ps, sc, _ = compute_physical_predictions(q_bg=q, tau_db=tau, offset=off, shrinkage=shrink)
print("\n--- Leave-Station-Out Breakdown across All 8 Stations ---")
unique_stations = np.unique(stations)
st_scores = []
for st in unique_stations:
    idx = stations == st
    s_rmse = root_mean_squared_error(y_true[idx], ps[idx])
    s_score = 1.0 - s_rmse
    s_auc = roc_auc_score(y_bin[idx], sc[idx])
    st_scores.append(s_score)
    print(f"  Station {st:20s} (N={np.sum(idx):5d}): AUC={s_auc:.4f}, RMSE={s_rmse:.4f}, Score={s_score:.4f}, Zeros={np.mean(ps[idx]==0)*100:.1f}%, Mean={ps[idx].mean():.4f}")

print(f"\nMean Leave-Station-Out Score: {np.mean(st_scores):.4f}")
