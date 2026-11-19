import sys
sys.path.insert(0, ".")
import pandas as pd
import numpy as np
from src.feats_vtuad import _q

test_df = pd.read_csv('data/raw/Test.csv')
data_cols = [c for c in test_df.columns if c != 'ID']
X = test_df[data_cols].to_numpy(dtype=np.float64).reshape(-1, 15, 25)
E = 10.0 ** (X / 10.0)
present = np.isfinite(X).all(axis=2)
tot_E = np.nansum(E, axis=(1, 2))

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

print('--- Test Grid Scan for (offset, shrink, tau) ---')
for tau in [4.0, 4.5]:
    for off in [0.20, 0.22, 0.24, 0.26]:
        for shrink in [0.28, 0.30, 0.32]:
            p = np.where(hump_db >= tau, np.clip((raw_share - off) * shrink, 0.0, 1.0), 0.0)
            if 0.125 <= p.mean() <= 0.135:
                print(f'tau={tau:.1f}, off={off:.2f}, shrink={shrink:.2f} -> Mean={p.mean():.4f}, Zeros={(p==0).mean()*100:.1f}%, Max={p.max():.4f}')
