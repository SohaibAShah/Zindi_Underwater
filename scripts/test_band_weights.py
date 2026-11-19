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
E_bg = _q(E, q, axis=1)[:, None, :] # (N, 1, 25)
E_add = np.maximum(0.0, E - E_bg) # (N, 15, 25)

# Band center frequencies in Hz
centres = 10.0 ** (1.5 + 0.1 * np.arange(25))

# Baseline: 50% broadband + 50% propulsion (bands 2-16)
PROP_BANDS = slice(2, 17)
raw_share_bb = np.nansum(E_add, axis=(1, 2)) / (tot_E + 1e-12)
tot_E_prop = np.nansum(E[:, :, PROP_BANDS], axis=(1, 2))
raw_share_prop = np.nansum(E_add[:, :, PROP_BANDS], axis=(1, 2)) / (tot_E_prop + 1e-12)
base_share = 0.50 * raw_share_bb + 0.50 * raw_share_prop

# Propulsion transit hump
min_E_prop = np.nansum(E[:, :, PROP_BANDS], axis=2)
min_E_prop_clean = np.where(present, min_E_prop, np.nan)
min_E_prop_3d = min_E_prop_clean[:, :, None]

bg_prop = _q(min_E_prop_3d, q, axis=1)[:, 0]
max_prop = np.nanmax(min_E_prop_clean, axis=1)
hump_prop = max_prop / (bg_prop + 1e-12)
hump_db = 10.0 * np.log10(hump_prop + 1e-12)
hump_mask = hump_db >= 4.5

# Test different band weighting profiles:
# 1. Baseline
p_base = np.where(hump_mask, np.clip((base_share - 0.20) * 0.30, 0.0, 1.0), 0.0)
st_scores_base = [1.0 - root_mean_squared_error(y_true[stations == st], p_base[stations == st]) for st in unique_stations]
print(f"Baseline (V3) LSO Score: {np.mean(st_scores_base):.5f} | Mean: {p_base.mean():.4f}")

# 2. Smooth Gaussian band weighting centered on 200 Hz (diesel propulsion core)
for center_hz in [150.0, 200.0, 250.0, 300.0]:
    for sigma_oct in [1.5, 2.0, 2.5]:
        # Octave distance from center
        oct_dist = np.log2(centres / center_hz)
        weights = np.exp(-0.5 * (oct_dist / sigma_oct) ** 2)
        weights /= weights.sum() # (25,)
        
        # Weighted excess
        w_E_add = np.nansum(E_add * weights[None, None, :], axis=(1, 2))
        w_E_tot = np.nansum(E * weights[None, None, :], axis=(1, 2))
        w_share = w_E_add / (w_E_tot + 1e-12)
        
        # Blend with broadband
        for alpha in [0.4, 0.5, 0.6]:
            comb = (1.0 - alpha) * raw_share_bb + alpha * w_share
            for off in [0.18, 0.20]:
                for shrink in [0.30, 0.32, 0.35]:
                    p = np.where(hump_mask, np.clip((comb - off) * shrink, 0.0, 1.0), 0.0)
                    st_scores = [1.0 - root_mean_squared_error(y_true[stations == st], p[stations == st]) for st in unique_stations]
                    lso = np.mean(st_scores)
                    if lso > 0.8068:
                        print(f"center={center_hz:4.0f}Hz, sig={sigma_oct:.1f}, a={alpha:.1f}, off={off:.2f}, shrink={shrink:.2f} -> LSO: {lso:.5f} | Mean: {p.mean():.4f}")
