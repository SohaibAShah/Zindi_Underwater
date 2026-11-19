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

q = 0.30
PROP_BANDS = slice(2, 17) # 50 Hz to 1250 Hz
min_E_prop = np.nansum(E[:, :, PROP_BANDS], axis=2)
min_E_prop_clean = np.where(present, min_E_prop, np.nan)
min_E_prop_3d = min_E_prop_clean[:, :, None]

bg_prop = _q(min_E_prop_3d, q, axis=1)[:, 0]
max_prop = np.nanmax(min_E_prop_clean, axis=1)
hump_prop = max_prop / (bg_prop + 1e-12)
hump_db = 10.0 * np.log10(hump_prop + 1e-12)

print("=== Distribution of Propulsion Hump (dB) on Test.csv ===")
for threshold in [3.0, 3.5, 4.0, 4.5, 5.0, 5.5, 6.0, 7.0, 8.0, 10.0]:
    cnt = (hump_db < threshold).sum()
    pct = cnt / len(hump_db) * 100
    print(f"hump_db < {threshold:4.1f} dB : {cnt:4d} windows ({pct:5.1f}%) zeroed")
