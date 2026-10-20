import pandas as pd
import numpy as np
import subprocess
import io

# Load Submission 2 from Git (the 0.761896 model)
out = subprocess.check_output(["git", "show", "d6b910f:submissions/sub_hurdle_ensemble_weighted.csv"])
df = pd.read_csv(io.BytesIO(out))

share = df["share_added_vessel"].values.copy()
score = df["score_added_vessel"].values.copy()

print("Original Submission 2:")
print(f"  Mean share: {np.mean(share):.4f}, zeros: {(share == 0).mean()*100:.1f}%, Public Score: 0.761896787")

# Let's create:
# Option A: Zero-Thresholded Submission 2
# Set lowest 35% of score to exactly 0.0
thresh_35 = np.percentile(score, 35)
share_thresh = np.where(score > thresh_35, share, 0.0)
print(f"\nOption A: Thresholded at 35th percentile (thresh={thresh_35:.4f}):")
print(f"  Mean share: {np.mean(share_thresh):.4f}, zeros: {(share_thresh == 0).mean()*100:.1f}%")
print(f"  Positive mean: {np.mean(share_thresh[share_thresh > 0]):.4f}")

# Option B: Calibrated to Target Mean = 0.10 (Matching starter baseline)
scale_factor_10 = 0.10 / np.mean(share_thresh)
share_calib_10 = share_thresh * scale_factor_10
print(f"\nOption B: Thresholded + Calibrated to mean=0.10:")
print(f"  Mean share: {np.mean(share_calib_10):.4f}, zeros: {(share_calib_10 == 0).mean()*100:.1f}%")
print(f"  Positive mean: {np.mean(share_calib_10[share_calib_10 > 0]):.4f}")
print(f"  Max share: {np.max(share_calib_10):.4f}")

# Option C: Calibrated to Target Mean = 0.12
scale_factor_12 = 0.12 / np.mean(share_thresh)
share_calib_12 = share_thresh * scale_factor_12
print(f"\nOption C: Thresholded + Calibrated to mean=0.12:")
print(f"  Mean share: {np.mean(share_calib_12):.4f}, zeros: {(share_calib_12 == 0).mean()*100:.1f}%")
print(f"  Positive mean: {np.mean(share_calib_12[share_calib_12 > 0]):.4f}")
print(f"  Max share: {np.max(share_calib_12):.4f}")
