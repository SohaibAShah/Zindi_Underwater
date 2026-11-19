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
X = d["X"][:N].astype(np.float64) # (N, 15, 25)
y_true = d["y"][:N].astype(np.float64)
stations = d["station"][:N]

E = 10.0 ** (X / 10.0)
present = np.isfinite(X).all(axis=2)
tot_E = np.nansum(E, axis=(1, 2))

# Background floor per band (30th percentile)
q = 0.30
bg_db = _q(X, q, axis=1)[:, None, :] # (N, 1, 25) in dB
bg_E = 10.0 ** (bg_db / 10.0)

# Propulsion band hump
min_E_prop = np.nansum(E[:, :, 2:17], axis=2)
min_E_clean = np.where(present, min_E_prop, np.nan)
bg_prop = _q(min_E_clean[:, :, None], q, axis=1)[:, 0]
max_prop = np.nanmax(min_E_clean, axis=1)
hump_db = 10.0 * np.log10(max_prop / (bg_prop + 1e-12) + 1e-12)

# Test cell-level physical SNR margin
print("\n--- Testing Cell-Level Physical SNR Formulation ---")
for delta_wave in [1.5, 2.0, 2.5, 3.0, 3.5, 4.0]:
    delta_db = np.maximum(0.0, X - bg_db - delta_wave)
    # Energy fraction per cell: 1 - 10^(-delta_db/10)
    frac_cell = 1.0 - 10.0 ** (-delta_db / 10.0)
    E_add_cell = E * frac_cell
    raw_share_phys = np.nansum(E_add_cell, axis=(1, 2)) / (tot_E + 1e-12)
    
    for tau in [3.5, 4.0, 4.5]:
        pred = np.where(hump_db >= tau, raw_share_phys, 0.0)
        score = 1.0 - root_mean_squared_error(y_true, pred)
        print(f"delta_wave={delta_wave:3.1f} dB, tau={tau:3.1f} dB -> Score: {score:.5f} (RMSE: {1.0 - score:.5f}), Pred Mean: {pred.mean():.4f}, Zeros: {(pred==0).mean()*100:.1f}%")
