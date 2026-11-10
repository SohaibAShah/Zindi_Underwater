import sys
sys.path.insert(0, ".")
import numpy as np
import pandas as pd
from src.feats_vtuad import _q, LOW, MID, HIGH

test = pd.read_csv("data/raw/Test.csv")
cols = [c for c in test.columns if c != "ID"]
X_te = test[cols].values.reshape(-1, 15, 25).astype(np.float64)

E_te = 10 ** (X_te / 10)
present_te = np.isfinite(X_te).all(axis=2)

min_E_te = np.nansum(E_te, axis=2)
min_E_clean = np.where(present_te, min_E_te, np.nan)
min_E_3d = min_E_clean[:, :, None]

bg_med_te = _q(min_E_3d, 0.50, axis=1)[:, 0]
bg_p20_te = _q(min_E_3d, 0.20, axis=1)[:, 0]
bg_min_te = _q(min_E_3d, 0.00, axis=1)[:, 0]

max_te = np.nanmax(min_E_clean, axis=1)

contrast_med_te = 10 * np.log10(max_te / (bg_med_te + 1e-12))
contrast_p20_te = 10 * np.log10(max_te / (bg_p20_te + 1e-12))
contrast_min_te = 10 * np.log10(max_te / (bg_min_te + 1e-12))

print("--- Test.csv Broadband Contrast Distributions (1,500 windows) ---")
for name, arr in [("Peak / Median dB", contrast_med_te), ("Peak / 20th-pctile dB", contrast_p20_te), ("Peak / Min dB", contrast_min_te)]:
    print(f"\n{name}:")
    print(f"  min: {arr.min():.2f}, 10%: {np.percentile(arr, 10):.2f}, 25%: {np.percentile(arr, 25):.2f}, 50%: {np.percentile(arr, 50):.2f}, 75%: {np.percentile(arr, 75):.2f}, 90%: {np.percentile(arr, 90):.2f}, max: {arr.max():.2f}")

# Look at histogram of Peak / Median dB:
hist, bins = np.histogram(contrast_med_te, bins=[0, 1, 2, 3, 4, 5, 6, 8, 10, 15, 25, 50])
print("\nHistogram of Peak / Median dB in Test.csv:")
for b_lo, b_hi, h in zip(bins[:-1], bins[1:], hist):
    print(f"  [{b_lo:2d}, {b_hi:2d}) dB: {h:4d} windows ({h/len(test)*100:5.1f}%)")
