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

# Low bands: 0 to 8 (31.6 Hz - 250 Hz)
# Mid bands: 8 to 14 (316 Hz - 1000 Hz)
# High bands: 14 to 25 (1258 Hz - 7943 Hz)
low_lin = np.sum(lin[:, :, :8], axis=2) # shape (1500, 15)
total_lin = np.sum(lin, axis=2)        # shape (1500, 15)

# Calculate low-frequency temporal dynamic range
low_floor = np.percentile(low_lin, 15, axis=1, keepdims=True)
low_excess = np.maximum(0.0, low_lin - low_floor)
low_excess_total = np.sum(low_excess, axis=1) # shape (1500,)
window_total = np.sum(total_lin, axis=1)       # shape (1500,)

low_excess_share = low_excess_total / (window_total + 1e-12)
print("Low-frequency excess share (31.6 Hz - 250 Hz):")
print(pd.Series(low_excess_share).describe())

# Check correlation with our best model's predictions (Sub 2)
import subprocess, io
out = subprocess.check_output(["git", "show", "d6b910f:submissions/sub_hurdle_ensemble_weighted.csv"])
df_sub2 = pd.read_csv(io.BytesIO(out))

r_low = np.corrcoef(low_excess_share, df_sub2["share_added_vessel"])[0, 1]
print(f"\nCorrelation between low_excess_share and Sub 2 GBDT share: {r_low:.4f}")
