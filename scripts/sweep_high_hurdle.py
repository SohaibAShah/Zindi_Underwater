import sys
sys.path.insert(0, ".")
from pathlib import Path
import numpy as np
import pandas as pd
from src.feats_vtuad import _q

ROOT = Path(__file__).resolve().parents[1]

# 1. Load Test.csv
test_df = pd.read_csv(ROOT / "data/raw/Test.csv")
data_cols = [c for c in test_df.columns if c != "ID"]
X_tst = test_df[data_cols].to_numpy(dtype=np.float64).reshape(-1, 15, 25)

E_tst = 10.0 ** (X_tst / 10.0)
present_tst = np.isfinite(X_tst).all(axis=2)
tot_E_tst = np.nansum(E_tst, axis=(1, 2))

q = 0.30
E_bg_tst = _q(E_tst, q, axis=1)[:, None, :]
E_add_tst = np.maximum(0.0, E_tst - E_bg_tst)
raw_share_tst = np.nansum(E_add_tst, axis=(1, 2)) / (tot_E_tst + 1e-12)

SHIP_BANDS = slice(3, 16)
min_E_ship_tst = np.nansum(E_tst[:, :, SHIP_BANDS], axis=2)
min_E_ship_clean_tst = np.where(present_tst, min_E_ship_tst, np.nan)
min_E_ship_3d_tst = min_E_ship_clean_tst[:, :, None]

bg_ship_tst = _q(min_E_ship_3d_tst, q, axis=1)[:, 0]
max_ship_tst = np.nanmax(min_E_ship_clean_tst, axis=1)
hump_ratio_tst = max_ship_tst / (bg_ship_tst + 1e-12)
hump_db_tst = 10.0 * np.log10(hump_ratio_tst + 1e-12)

print("--- High-Threshold Physical Hurdle Sweep on Test.csv ---")
print(f"{'tau (dB)':>10s} | {'offset':>8s} | {'shrink':>8s} | {'Test Mean':>10s} | {'Test Zeros %':>12s} | {'Positive Count':>14s} | {'Pos Mean':>10s}")
print("-" * 85)

for tau in [8.0, 10.0, 12.0, 14.0, 15.0, 16.0, 18.0]:
    for off in [0.20, 0.30, 0.40]:
        for shrink in [0.05, 0.10, 0.15, 0.20]:
            hump_mask = hump_db_tst >= tau
            pred = np.where(hump_mask, np.clip((raw_share_tst - off) * shrink, 0.0, 1.0), 0.0)
            zeros_p = (pred == 0).mean() * 100
            pos_cnt = (pred > 0).sum()
            pos_mean = pred[pred > 0].mean() if pos_cnt > 0 else 0
            
            if 60.0 <= zeros_p <= 92.0 and 0.005 <= pred.mean() <= 0.05:
                print(f"{tau:10.1f} | {off:8.2f} | {shrink:8.2f} | {pred.mean():10.4f} | {zeros_p:11.1f}% | {pos_cnt:14d} | {pos_mean:10.4f}")
