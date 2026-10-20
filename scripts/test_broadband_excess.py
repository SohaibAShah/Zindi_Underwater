import pandas as pd
import numpy as np
import subprocess, io

# Load Submission 2 GBDT predictions
out = subprocess.check_output(["git", "show", "d6b910f:submissions/sub_hurdle_ensemble_weighted.csv"])
df_sub2 = pd.read_csv(io.BytesIO(out))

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

# Broadband energy per minute (shape 1500, 15)
bb_minute = np.sum(lin, axis=2)

# Dynamic prominence of loudest 3 minutes over remaining 12 minutes
sorted_bb = np.sort(bb_minute, axis=1) # ascending
quiet_12_mean = np.mean(sorted_bb[:, :12], axis=1)
loud_3_mean = np.mean(sorted_bb[:, 12:], axis=1)
prominence_ratio = (loud_3_mean + 1e-12) / (quiet_12_mean + 1e-12)

# Excess energy of loud minutes over quiet baseline
quiet_floor = np.percentile(bb_minute, 25, axis=1, keepdims=True)
bb_excess = np.maximum(0.0, bb_minute - quiet_floor)
bb_excess_share = np.sum(bb_excess, axis=1) / (np.sum(bb_minute, axis=1) + 1e-12)

gbdt_share = df_sub2["share_added_vessel"].values
gbdt_score = df_sub2["score_added_vessel"].values

r_prom = np.corrcoef(prominence_ratio, gbdt_share)[0, 1]
r_excess = np.corrcoef(bb_excess_share, gbdt_share)[0, 1]

print(f"Correlation between loud/quiet prominence ratio and GBDT share: {r_prom:.4f}")
print(f"Correlation between broadband excess share and GBDT share: {r_excess:.4f}")
print("Broadband excess share summary:")
print(pd.Series(bb_excess_share).describe())
