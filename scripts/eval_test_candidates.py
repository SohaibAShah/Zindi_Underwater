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

E = 10.0 ** (X / 10.0)
present = np.isfinite(X).all(axis=2)
tot_E = np.nansum(E, axis=(1, 2))
unique_stations = np.unique(stations)

q = 0.25
E_bg = _q(E, q, axis=1)[:, None, :]
E_add = np.maximum(0.0, E - E_bg)
raw_share_bb = np.nansum(E_add, axis=(1, 2)) / (tot_E + 1e-12)

PROP_BANDS = slice(3, 16)
tot_E_prop = np.nansum(E[:, :, PROP_BANDS], axis=(1, 2))
raw_share_prop = np.nansum(E_add[:, :, PROP_BANDS], axis=(1, 2)) / (tot_E_prop + 1e-12)
raw_share = 0.40 * raw_share_bb + 0.60 * raw_share_prop

min_E_prop = np.nansum(E[:, :, PROP_BANDS], axis=2)
min_E_prop_clean = np.where(present, min_E_prop, np.nan)
min_E_prop_3d = min_E_prop_clean[:, :, None]

bg_prop = _q(min_E_prop_3d, q, axis=1)[:, 0]
max_prop = np.nanmax(min_E_prop_clean, axis=1)
hump_prop = max_prop / (bg_prop + 1e-12)
hump_db = 10.0 * np.log10(hump_prop + 1e-12)

candidates = [
    (4.0, 0.20, 0.28),
    (4.0, 0.22, 0.28),
    (4.0, 0.22, 0.30),
    (4.0, 0.24, 0.30),
    (4.0, 0.26, 0.32),
    (4.5, 0.20, 0.28),
    (4.5, 0.22, 0.28),
    (4.5, 0.24, 0.30),
    (4.5, 0.26, 0.32),
    # And our champion v3 for baseline comparison:
    # q=0.30, bands=(2,17), w=0.5, tau=4.5, off=0.20, shrink=0.30
]

print("\n--- Leave-Station-Out Evaluation on synth_s2 ---")
for tau, off, shrink in candidates:
    pred = np.where(hump_db >= tau, np.clip((raw_share - off) * shrink, 0.0, 1.0), 0.0)
    st_scores = [1.0 - root_mean_squared_error(y_true[stations == st], pred[stations == st]) for st in unique_stations]
    lso_score = np.mean(st_scores)
    overall_score = 1.0 - root_mean_squared_error(y_true, pred)
    print(f"tau={tau:.1f}, off={off:.2f}, shrink={shrink:.2f} | LSO Score: {lso_score:.5f} | Overall: {overall_score:.5f} | Mean: {pred.mean():.4f} | Zeros: {(pred==0).mean()*100:.1f}%")
