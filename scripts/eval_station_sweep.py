import sys
sys.path.insert(0, ".")
from pathlib import Path
import numpy as np
from sklearn.metrics import root_mean_squared_error, roc_auc_score
from src.feats_vtuad import _q

ROOT = Path(__file__).resolve().parents[1]

print("Loading 100,000 windows from synth_s2.npz...", flush=True)
d = np.load(ROOT / "data/processed/synth/synth_s2.npz", allow_pickle=False)
N = 100000
X = d["X"][:N].astype(np.float64)
y_true = d["y"][:N].astype(np.float64)
stations = d["station"][:N]
y_bin = (y_true > 0).astype(int)

E = 10 ** (X / 10)
present = np.isfinite(X).all(axis=2)
tot_E = np.nansum(E, axis=(1, 2))

q = 0.30
E_bg = _q(E, q, axis=1)[:, None, :]
E_add = np.maximum(0.0, E - E_bg)
raw_share = np.nansum(E_add, axis=(1, 2)) / (tot_E + 1e-12)

SHIP_BANDS = slice(3, 16)
min_E_ship = np.nansum(E[:, :, SHIP_BANDS], axis=2)
min_E_ship_clean = np.where(present, min_E_ship, np.nan)
min_E_ship_3d = min_E_ship_clean[:, :, None]

bg_ship = _q(min_E_ship_3d, q, axis=1)[:, 0]
max_ship = np.nanmax(min_E_ship_clean, axis=1)
hump_ratio = max_ship / (bg_ship + 1e-12)
hump_db = 10.0 * np.log10(hump_ratio + 1e-12)

print("\n--- Leave-Station-Out CV for Candidate Physical Parameter Sets ---")
candidates = [
    (4.0, 0.20, 0.30),
    (4.5, 0.20, 0.30),
    (5.0, 0.20, 0.30),
    (4.5, 0.25, 0.35),
    (5.0, 0.25, 0.35),
]

unique_stations = np.unique(stations)

for tau, off, shrink in candidates:
    pred = np.where(hump_db >= tau, np.clip((raw_share - off) * shrink, 0.0, 1.0), 0.0)
    overall_rmse = root_mean_squared_error(y_true, pred)
    overall_score = 1.0 - overall_rmse
    
    st_scores = []
    for st in unique_stations:
        idx = stations == st
        s_score = 1.0 - root_mean_squared_error(y_true[idx], pred[idx])
        st_scores.append(s_score)
        
    mean_st_score = np.mean(st_scores)
    print(f"tau={tau:3.1f} dB, off={off:4.2f}, shrink={shrink:4.2f} -> Overall: {overall_score:.5f} (RMSE: {overall_rmse:.5f}) | Mean LSO: {mean_st_score:.5f} | Zeros: {(pred==0).mean()*100:4.1f}% | Pred Mean: {pred.mean():.4f}")
