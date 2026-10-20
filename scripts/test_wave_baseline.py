import pandas as pd
import numpy as np

test = pd.read_csv("data/raw/Test.csv")
acoustic_cols = [c for c in test.columns if c != "ID"]
X = test[acoustic_cols].values.reshape(-1, 15, 25)

lin = np.power(10.0, (np.clip(X, 20.0, 160.0) - 60.0) / 10.0)

# Impute NaNs along time axis
for i in range(len(lin)):
    mat = lin[i]
    if np.isnan(mat).any():
        meds = np.nanmedian(mat, axis=0)
        meds = np.where(np.isnan(meds), np.nanmedian(mat), meds)
        for c in range(25):
            nan_r = np.isnan(mat[:, c])
            mat[nan_r, c] = meds[c]
        lin[i] = mat

# Calculate physical excess energy above median/20th percentile
floor = np.percentile(lin, 20, axis=1, keepdims=True)
excess = np.maximum(0.0, lin - floor)
raw_share = np.sum(excess, axis=(1, 2)) / (np.sum(lin, axis=(1, 2)) + 1e-12)

# Wave fluctuation baseline: pure ambient ocean noise has raw_share ~ 0.50 - 0.60
for wave_baseline in [0.45, 0.50, 0.55, 0.60, 0.65]:
    calibrated = np.maximum(0.0, (raw_share - wave_baseline) / (1.0 - wave_baseline))
    print(f"\nWave Baseline = {wave_baseline:.2f}:")
    print(f"  Zeros: {(calibrated == 0).mean()*100:.1f}%")
    print(f"  Mean : {np.mean(calibrated):.4f}")
    print(f"  Median: {np.median(calibrated):.4f}")
    print(f"  Positive Mean: {np.mean(calibrated[calibrated > 0]):.4f}")
    print(f"  Max  : {np.max(calibrated):.4f}")
