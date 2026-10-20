import pandas as pd
import numpy as np

test = pd.read_csv("data/raw/Test.csv")
acoustic_cols = [c for c in test.columns if c != "ID"]
X = test[acoustic_cols].values.reshape(-1, 15, 25)

# Scaled linear energy
lin = np.power(10.0, (np.clip(X, 20.0, 160.0) - 60.0) / 10.0)

# Impute NaNs along time axis with band median
for i in range(len(lin)):
    mat = lin[i]
    if np.isnan(mat).any():
        meds = np.nanmedian(mat, axis=0)
        meds = np.where(np.isnan(meds), np.nanmedian(mat), meds)
        for c in range(25):
            nan_r = np.isnan(mat[:, c])
            mat[nan_r, c] = meds[c]
        lin[i] = mat

# 1. Total energy per minute (shape 1500, 15)
minute_energy = np.sum(lin, axis=2)
# Low-band energy per minute (bands 0 to 8: 31.6 Hz - 250 Hz)
minute_low = np.sum(lin[:, :, :8], axis=2)

# Metrics:
# A. Peak to median ratio
peak_to_med = np.max(minute_energy, axis=1) / (np.median(minute_energy, axis=1) + 1e-12)
# B. Top 3 minutes share of total energy
sorted_mins = np.sort(minute_energy, axis=1)[:, ::-1]
top3_share = np.sum(sorted_mins[:, :3], axis=1) / (np.sum(minute_energy, axis=1) + 1e-12)
# C. Low band peak prominence
low_peak_to_med = np.max(minute_low, axis=1) / (np.median(minute_low, axis=1) + 1e-12)

print("Peak to median ratio:")
print(pd.Series(peak_to_med).describe())

print("\nTop 3 minutes share (0.20 = perfectly uniform across 15 min):")
print(pd.Series(top3_share).describe())

print("\nLow-band peak to median ratio:")
print(pd.Series(low_peak_to_med).describe())

# How many windows look like pure stationary background?
# In perfectly uniform noise, top 3 / 15 minutes is 3/15 = 0.20
# Mild wave fluctuation: top 3 is 0.22 - 0.28
# Vessel passage: top 3 is > 0.40
print("\nTop 3 share percentiles:")
for p in [10, 20, 30, 40, 50, 60, 70, 80, 90]:
    print(f"  {p}th: {np.percentile(top3_share, p):.3f}")
