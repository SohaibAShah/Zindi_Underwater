import sys
sys.path.insert(0, ".")
from pathlib import Path
import numpy as np
import pandas as pd
from src.feats_vtuad import _q

ROOT = Path(__file__).resolve().parents[1]

test_df = pd.read_csv(ROOT / "data/raw/Test.csv")
ids = test_df["ID"].values
data_cols = [c for c in test_df.columns if c != "ID"]
X = test_df[data_cols].to_numpy(dtype=np.float64).reshape(-1, 15, 25)

E = 10.0 ** (X / 10.0)
present = np.isfinite(X).all(axis=2)
tot_E = np.nansum(E, axis=(1, 2))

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

tau = 4.5
hump_mask = hump_db >= tau

print("=== Evaluating Higher Shrinkage on Test.csv (tau=4.5 dB) ===")
for off in [0.18, 0.20]:
    for shrink in [0.30, 0.32, 0.34, 0.35]:
        p = np.where(hump_mask, np.clip((raw_share - off) * shrink, 0.0, 1.0), 0.0)
        print(f"off={off:.2f}, shrink={shrink:.2f} -> Test Mean: {p.mean():.4f}, Std: {p.std():.4f}, Zeros: {(p==0).mean()*100:.1f}%, Max: {p.max():.4f}")
