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

q = 0.30
E_bg = _q(E, q, axis=1)[:, None, :]
E_add = np.maximum(0.0, E - E_bg)

# Broadband
raw_share_bb = np.nansum(E_add, axis=(1, 2)) / (tot_E + 1e-12)

# Gaussian weighted propulsion (300 Hz center, 1.5 octaves)
centres = 10.0 ** (1.5 + 0.1 * np.arange(25))
oct_dist = np.log2(centres / 300.0)
weights = np.exp(-0.5 * (oct_dist / 1.5) ** 2)
weights /= weights.sum()

w_E_add = np.nansum(E_add * weights[None, None, :], axis=(1, 2))
w_E_tot = np.nansum(E * weights[None, None, :], axis=(1, 2))
raw_share_weighted = w_E_add / (w_E_tot + 1e-12)

# Propulsion transit hump (bands 2-16)
PROP_BANDS = slice(2, 17)
min_E_prop = np.nansum(E[:, :, PROP_BANDS], axis=2)
min_E_prop_clean = np.where(present, min_E_prop, np.nan)
min_E_prop_3d = min_E_prop_clean[:, :, None]

bg_prop = _q(min_E_prop_3d, q, axis=1)[:, 0]
max_prop = np.nanmax(min_E_prop_clean, axis=1)
hump_prop = max_prop / (bg_prop + 1e-12)
hump_db = 10.0 * np.log10(hump_prop + 1e-12)
hump_mask = hump_db >= 4.5

print("\n--- Sweeping alpha and shrinkage on synth_s2 ---")
for alpha in [0.55, 0.60, 0.65, 0.70, 0.75]:
    comb = (1.0 - alpha) * raw_share_bb + alpha * raw_share_weighted
    for off in [0.18, 0.20]:
        for shrink in [0.30, 0.32, 0.35]:
            p = np.where(hump_mask, np.clip((comb - off) * shrink, 0.0, 1.0), 0.0)
            st_scores = [1.0 - root_mean_squared_error(y_true[stations == st], p[stations == st]) for st in unique_stations]
            lso = np.mean(st_scores)
            if lso > 0.8073:
                print(f"alpha={alpha:.2f}, off={off:.2f}, shrink={shrink:.2f} -> LSO: {lso:.5f} | Mean: {p.mean():.4f}")
