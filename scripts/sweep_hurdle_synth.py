import sys
sys.path.insert(0, ".")
from pathlib import Path
import numpy as np
from sklearn.metrics import root_mean_squared_error
from src.feats_vtuad import _q

ROOT = Path(__file__).resolve().parents[1]

print("Loading synth_s2.npz...")
d = np.load(ROOT / "data/processed/synth/synth_s2.npz", allow_pickle=False)
N = 100000
X = d["X"][:N].astype(np.float64)
y_true = d["y"][:N].astype(np.float64)
stations = d["station"][:N]
unique_stations = np.unique(stations)

E = 10.0 ** (X / 10.0)
present = np.isfinite(X).all(axis=2)
tot_E = np.nansum(E, axis=(1, 2))

# Background floor
q = 0.30
E_bg = _q(E, q, axis=1)[:, None, :]
E_add = np.maximum(0.0, E - E_bg)
raw_share_bb = np.nansum(E_add, axis=(1, 2)) / (tot_E + 1e-12)

PROP_BANDS = slice(2, 17) # 50 Hz to 1250 Hz
tot_E_prop = np.nansum(E[:, :, PROP_BANDS], axis=(1, 2))
raw_share_prop = np.nansum(E_add[:, :, PROP_BANDS], axis=(1, 2)) / (tot_E_prop + 1e-12)
raw_share = 0.50 * raw_share_bb + 0.50 * raw_share_prop

min_E_prop = np.nansum(E[:, :, PROP_BANDS], axis=2)
min_E_prop_clean = np.where(present, min_E_prop, np.nan)
min_E_prop_3d = min_E_prop_clean[:, :, None]

bg_prop = _q(min_E_prop_3d, q, axis=1)[:, 0]
max_prop = np.nanmax(min_E_prop_clean, axis=1)
hump_prop = max_prop / (bg_prop + 1e-12)
hump_db = 10.0 * np.log10(hump_prop + 1e-12)

print("\n--- Sweeping Hurdle tau on synth_s2 ---")
for tau in [4.5, 5.0, 5.5, 6.0, 6.5]:
    for off in [0.15, 0.18, 0.20]:
        for shrink in [0.28, 0.30, 0.32, 0.35, 0.38]:
            p = np.where(hump_db >= tau, np.clip((raw_share - off) * shrink, 0.0, 1.0), 0.0)
            
            # Check leave-station-out score
            st_scores = [1.0 - root_mean_squared_error(y_true[stations == st], p[stations == st]) for st in unique_stations]
            lso = np.mean(st_scores)
            
            if lso > 0.8035:
                print(f"tau={tau:4.1f} dB, off={off:4.2f}, shrink={shrink:4.2f} | LSO Score: {lso:.5f} | Pred Mean: {p.mean():.4f} | Zeros: {(p==0).mean()*100:4.1f}%")
