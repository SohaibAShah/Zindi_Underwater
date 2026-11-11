import sys
sys.path.insert(0, ".")
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
test_df = pd.read_csv(ROOT / "data/raw/Test.csv")
data_cols = [c for c in test_df.columns if c != "ID"]
X = test_df[data_cols].to_numpy(dtype=np.float64).reshape(-1, 15, 25)

SHIP_BANDS = slice(3, 16)
Xc = X - np.nanmedian(X, axis=1, keepdims=True)
ship_env = np.nanmean(Xc[:, :, SHIP_BANDS], axis=2, keepdims=True)
num = np.nansum(Xc * ship_env, axis=1)
den = np.sqrt(np.nansum(Xc ** 2, axis=1) * np.nansum(ship_env ** 2, axis=1) + 1e-12)
corr = num / den
co_move = np.nanmean(corr[:, SHIP_BANDS], axis=1)

print("co_move summary:")
print("  min:", np.nanmin(co_move))
print("  mean:", np.nanmean(co_move))
print("  max:", np.nanmax(co_move))
print("  nans:", np.isnan(co_move).sum())
print("  zeros:", (co_move <= 0).sum())

E = 10.0 ** (X / 10.0)
present = np.isfinite(X).all(axis=2)
from src.feats_vtuad import _q
q = 0.30
min_E_ship = np.nansum(E[:, :, SHIP_BANDS], axis=2)
min_E_ship_clean = np.where(present, min_E_ship, np.nan)
min_E_ship_3d = min_E_ship_clean[:, :, None]
bg_ship = _q(min_E_ship_3d, q, axis=1)[:, 0]
max_ship = np.nanmax(min_E_ship_clean, axis=1)
hump_ratio = max_ship / (bg_ship + 1e-12)
hump_db = 10.0 * np.log10(hump_ratio + 1e-12)

evidence = np.log10(np.maximum(1.0, hump_ratio)) * np.maximum(0.0, co_move)
print("evidence summary:")
print("  min:", np.nanmin(evidence))
print("  mean:", np.nanmean(evidence))
print("  max:", np.nanmax(evidence))
print("  fraction <= 0:", (evidence <= 0).mean())
