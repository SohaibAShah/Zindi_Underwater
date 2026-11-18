import sys
sys.path.insert(0, ".")
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
test_df = pd.read_csv(ROOT / "data/raw/Test.csv")
data_cols = [c for c in test_df.columns if c != "ID"]
X_tst = test_df[data_cols].to_numpy(dtype=np.float64).reshape(-1, 15, 25)

# Band 23 (6.3 kHz) and Band 24 (7.9 kHz)
b23 = X_tst[:, :, 23]
b24 = X_tst[:, :, 24]

print("Test.csv Band 23 (6.3 kHz) summary:")
print("  Finite values fraction:", np.isfinite(b23).mean())
print("  Mean level (dB):", np.nanmean(b23))
print("  Std level (dB) :", np.nanstd(b23))
print("  Min level (dB) :", np.nanmin(b23))
print("  Max level (dB) :", np.nanmax(b23))

print("\nTest.csv Band 24 (7.9 kHz) summary:")
print("  Finite values fraction:", np.isfinite(b24).mean())
print("  Mean level (dB):", np.nanmean(b24))
print("  Std level (dB) :", np.nanstd(b24))
print("  Min level (dB) :", np.nanmin(b24))
print("  Max level (dB) :", np.nanmax(b24))

# Check temporal range in band 24 per test window
rng_b24 = np.nanmax(b24, axis=1) - np.nanmin(b24, axis=1)
print("\nBand 24 range (max - min) in Test.csv:")
print("  Min range :", np.nanmin(rng_b24))
print("  Median    :", np.nanmedian(rng_b24))
print("  90th pct  :", np.nanpercentile(rng_b24, 90))
print("  Max range :", np.nanmax(rng_b24))
