import sys
sys.path.insert(0, ".")
from pathlib import Path
import numpy as np
from sklearn.metrics import root_mean_squared_error
from src.feats_vtuad import _q

ROOT = Path(__file__).resolve().parents[1]
print("Loading synthetic data for leave-station-out cross-validation...")
d = np.load(ROOT / "data/processed/synth/synth_s2.npz", allow_pickle=False)
N = 50000
X = d["X"][:N].astype(np.float64)
y = d["y"][:N].astype(np.float64)
stations = d["station"][:N]
unique_st = np.unique(stations)

# Linear energy
E = 10.0 ** (X / 10.0)
present = np.isfinite(X).all(axis=2)
tot_E = np.nansum(E, axis=(1, 2))

# Gaussian spectral filter
centres = 10.0 ** (1.5 + 0.1 * np.arange(25))
oct_dist = np.log2(centres / 300.0)
weights = np.exp(-0.5 * (oct_dist / 1.5) ** 2)
weights /= weights.sum()

# Excess calculation
q = 0.30
E_bg = _q(E, q, axis=1)[:, None, :]
E_add = np.maximum(0.0, E - E_bg)
raw_share_bb = np.nansum(E_add, axis=(1, 2)) / (tot_E + 1e-12)

w_E_add = np.nansum(E_add * weights[None, None, :], axis=(1, 2))
w_E_tot = np.nansum(E * weights[None, None, :], axis=(1, 2))
raw_share_weighted = w_E_add / (w_E_tot + 1e-12)

# Propulsion transit hump
PROP_BANDS = slice(2, 17)
min_E_prop = np.nansum(E[:, :, PROP_BANDS], axis=2)
min_E_prop_clean = np.where(present, min_E_prop, np.nan)
min_E_prop_3d = min_E_prop_clean[:, :, None]
bg_prop = _q(min_E_prop_3d, q, axis=1)[:, 0]
max_prop = np.nanmax(min_E_prop_clean, axis=1)
hump_prop = max_prop / (bg_prop + 1e-12)
hump_db = 10.0 * np.log10(hump_prop + 1e-12)

# Compare hard hurdle vs smooth sigmoid hurdle
print("\n--- COMPARING HARD HURDLE VS SMOOTH HURDLE ON LSO CV ---")
alpha = 0.60
raw_share = (1.0 - alpha) * raw_share_bb + alpha * raw_share_weighted

# Hard hurdle
tau = 4.5
hump_mask = hump_db >= tau
p_hard = np.where(hump_mask, np.clip((raw_share - 0.20) * 0.30, 0.0, 1.0), 0.0)
rmse_hard = root_mean_squared_error(y, p_hard)
print(f"Hard hurdle (tau=4.5 dB) LSO CV Score: {1.0 - rmse_hard:.5f} (RMSE: {rmse_hard:.5f})")

# Soft sigmoid gate: gate = 1 / (1 + exp(-(hump_db - tau) / width))
for w in [0.5, 1.0, 1.5, 2.0]:
    gate = 1.0 / (1.0 + np.exp(-(hump_db - tau) / w))
    p_soft = gate * np.clip((raw_share - 0.20) * 0.30, 0.0, 1.0)
    rmse_soft = root_mean_squared_error(y, p_soft)
    print(f"Soft sigmoid gate (w={w:3.1f}) LSO CV Score: {1.0 - rmse_soft:.5f} (RMSE: {rmse_soft:.5f})")
