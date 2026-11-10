import sys
sys.path.insert(0, ".")
import numpy as np
import pandas as pd
from src.feats_vtuad import _q, LOW, MID, HIGH

d = np.load("data/processed/synth/synth_s2.npz", allow_pickle=False)
X = d["X"][:50000].astype(np.float64)
y_true = d["y"][:50000].astype(np.float64)
y_bin = (y_true > 0).astype(int)

E = 10 ** (X / 10)
present = np.isfinite(X).all(axis=2)

min_E_bb = np.nansum(E, axis=2) # (N, 15)
min_E_clean = np.where(present, min_E_bb, np.nan)
min_E_3d = min_E_clean[:, :, None]

# Check background at median (q=0.50) vs q=0.20
bg_med = _q(min_E_3d, 0.50, axis=1)[:, 0]
bg_p20 = _q(min_E_3d, 0.20, axis=1)[:, 0]
bg_min = _q(min_E_3d, 0.00, axis=1)[:, 0]

max_bb = np.nanmax(min_E_clean, axis=1)

# Check dB contrasts
db_contrast_med = 10 * np.log10(max_bb / (bg_med + 1e-12))
db_contrast_p20 = 10 * np.log10(max_bb / (bg_p20 + 1e-12))
db_contrast_min = 10 * np.log10(max_bb / (bg_min + 1e-12))

print("dB contrast (Peak / Median) by true share bins:")
df = pd.DataFrame({
    "y_true": y_true,
    "contrast_med": db_contrast_med,
    "contrast_p20": db_contrast_p20,
    "contrast_min": db_contrast_min,
})

df["bin"] = pd.cut(df["y_true"], [-0.01, 0.0001, 0.05, 0.15, 0.30, 0.50, 1.0], 
                   labels=["Zero", "0-5%", "5-15%", "15-30%", "30-50%", ">50%"])

stats = df.groupby("bin", observed=False)[["contrast_med", "contrast_p20", "contrast_min"]].agg(["mean", "median", "std"])
print(stats)
