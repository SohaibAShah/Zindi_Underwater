import sys
sys.path.insert(0, ".")
from pathlib import Path
import numpy as np
import pandas as pd
from src.feats_vtuad import _q

ROOT = Path(__file__).resolve().parents[1]
test_df = pd.read_csv(ROOT / "data/raw/Test.csv")
X = test_df[[c for c in test_df.columns if c != "ID"]].to_numpy(dtype=np.float64).reshape(-1, 15, 25)

E = 10.0 ** (X / 10.0)
present = np.isfinite(X).all(axis=2)
tot_E = np.nansum(E, axis=(1, 2))

q = 0.30
E_bg = _q(E, q, axis=1)[:, None, :]
E_add = np.maximum(0.0, E - E_bg)
raw_share = np.nansum(E_add, axis=(1, 2)) / (tot_E + 1e-12)

SHIP_BANDS = slice(3, 16)
min_E_ship = np.nansum(E[:, :, SHIP_BANDS], axis=2)
min_E_ship_clean = np.where(present, min_E_ship, np.nan)
min_E_ship_3d = min_E_ship_clean[:, :, None]

bg_ship = _q(min_E_ship_3d, q, axis=1)[:, 0]
max_ship = np.nanmax(min_E_ship_clean, axis=1)
hump_ratio = max_ship / (bg_ship + 1e-12)
hump_db = 10.0 * np.log10(hump_ratio + 1e-12)

print("--- Test Set Physical Quantiles (1,500 windows) ---")
print("raw_share quantiles:")
for p in [10, 25, 50, 75, 90, 95]:
    print(f"  p{p:02d}: {np.percentile(raw_share, p):.4f}")

print("\nhump_db quantiles (dB):")
for p in [10, 25, 50, 75, 90, 95]:
    print(f"  p{p:02d}: {np.percentile(hump_db, p):.4f}")

print(f"\nFraction with hump_db < 2.0 dB: {(hump_db < 2.0).mean()*100:.1f}%")
print(f"Fraction with hump_db < 3.0 dB: {(hump_db < 3.0).mean()*100:.1f}%")
print(f"Fraction with hump_db < 4.0 dB: {(hump_db < 4.0).mean()*100:.1f}%")
print(f"Fraction with hump_db < 5.0 dB: {(hump_db < 5.0).mean()*100:.1f}%")
