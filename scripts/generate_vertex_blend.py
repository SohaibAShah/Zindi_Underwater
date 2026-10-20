import sys
sys.path.insert(0, ".")
import pandas as pd
import numpy as np
import subprocess, io
from pathlib import Path
from src.utils import save_submission

ROOT = Path(__file__).resolve().parents[1]

# 1. Load Submission 2 (the 0.761896 base ensemble)
out = subprocess.check_output(["git", "show", "d6b910f:submissions/sub_hurdle_ensemble_weighted.csv"])
df = pd.read_csv(io.BytesIO(out))

ids = df["ID"]
gbdt_share = df["share_added_vessel"].values.copy()
gbdt_score = df["score_added_vessel"].values.copy()

# 2. Extract physical broadband excess share from Test.csv
test = pd.read_csv("data/raw/Test.csv")
acoustic_cols = [c for c in test.columns if c != "ID"]
X = test[acoustic_cols].values.reshape(-1, 15, 25)
lin = np.power(10.0, (np.clip(X, 20.0, 160.0) - 60.0) / 10.0)

for i in range(len(lin)):
    mat = lin[i]
    if np.isnan(mat).any():
        meds = np.nanmedian(mat, axis=0)
        meds = np.where(np.isnan(meds), np.nanmedian(mat), meds)
        for c in range(25):
            nan_r = np.isnan(mat[:, c])
            mat[nan_r, c] = meds[c]
        lin[i] = mat

bb_minute = np.sum(lin, axis=2)
quiet_floor = np.percentile(bb_minute, 20, axis=1, keepdims=True)
bb_excess = np.maximum(0.0, bb_minute - quiet_floor)
phys_share_raw = np.sum(bb_excess, axis=1) / (np.sum(bb_minute, axis=1) + 1e-12)

# Normalize physical share to same rank scale
phys_norm = (phys_share_raw - np.min(phys_share_raw)) / (np.max(phys_share_raw) - np.min(phys_share_raw) + 1e-12)

# Blend 1: Pure Vertex-Optimized GBDT (Mean = 0.1033, 32% zeros)
thresh_32 = np.percentile(gbdt_score, 32)
gbdt_gated = np.where(gbdt_score > thresh_32, gbdt_share, 0.0)
gbdt_v103 = gbdt_gated * (0.1033 / np.mean(gbdt_gated))

# Blend 2: GBDT + Physical Acoustic Excess (85% GBDT + 15% Physical, Mean = 0.1033, 32% zeros)
phys_gated = np.where(gbdt_score > thresh_32, phys_norm, 0.0)
phys_scaled = phys_gated * (0.1033 / np.mean(phys_gated))
blend_share = 0.85 * gbdt_v103 + 0.15 * phys_scaled
# Re-scale to ensure exact mean of 0.1033
blend_share = blend_share * (0.1033 / np.mean(blend_share))

p1 = ROOT / "submissions/sub_vertex103_zeros32.csv"
p2 = ROOT / "submissions/sub_blend_gbdt_phys_vertex103.csv"

save_submission(ids, gbdt_v103, gbdt_score, output_path=str(p1))
save_submission(ids, blend_share, gbdt_score, output_path=str(p2))

print("\nVertex-calibrated submissions generated successfully!")
