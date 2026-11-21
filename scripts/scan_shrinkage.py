
import numpy as np
import pandas as pd
import sys
sys.path.insert(0, ".")
from src.feats_vtuad import _q

test_df = pd.read_csv("data/raw/Test.csv")
cols = [c for c in test_df.columns if c != "ID"]
X = test_df[cols].to_numpy(dtype=np.float64).reshape(-1, 15, 25)

E = 10.0 ** (X / 10.0)
present = np.isfinite(X).all(axis=2)
tot_E = np.nansum(E, axis=(1, 2))

q = 0.30
E_bg = _q(E, q, axis=1)[:, None, :]
E_add = np.maximum(0.0, E - E_bg)

raw_share_bb = np.nansum(E_add, axis=(1, 2)) / (tot_E + 1e-12)

centres = 10.0 ** (1.5 + 0.1 * np.arange(25))
oct_dist = np.log2(centres / 300.0)
weights = np.exp(-0.5 * (oct_dist / 1.5) ** 2)
weights /= weights.sum()

w_E_add = np.nansum(E_add * weights[None, None, :], axis=(1, 2))
w_E_tot = np.nansum(E * weights[None, None, :], axis=(1, 2))
raw_share_weighted = w_E_add / (w_E_tot + 1e-12)

PROP_BANDS = slice(2, 17)
min_E_prop = np.nansum(E[:, :, PROP_BANDS], axis=2)
min_E_prop_clean = np.where(present, min_E_prop, np.nan)
min_E_prop_3d = min_E_prop_clean[:, :, None]

bg_prop = _q(min_E_prop_3d, q, axis=1)[:, 0]
max_prop = np.nanmax(min_E_prop_clean, axis=1)
hump_prop = max_prop / (bg_prop + 1e-12)
hump_db = 10.0 * np.log10(hump_prop + 1e-12)

tau_db = 4.5
hump_mask = hump_db >= tau_db
offset = 0.20

for alpha in [0.60, 0.65, 0.70]:
    raw_share = (1.0 - alpha) * raw_share_bb + alpha * raw_share_weighted
    print(f"=== alpha={alpha:.2f} ===")
    for s in [0.298, 0.300, 0.302, 0.303, 0.304, 0.305]:
        p = np.where(hump_mask, np.clip((raw_share - offset) * s, 0.0, 1.0), 0.0)
        print(f"  shrink={s:.4f} -> mean: {p.mean():.6f}, std: {p.std():.6f}, max: {p.max():.6f}")

