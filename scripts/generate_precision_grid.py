import sys
sys.path.insert(0, ".")
import pandas as pd
import numpy as np
import subprocess
import io
from pathlib import Path
from src.utils import save_submission

ROOT = Path(__file__).resolve().parents[1]

# Load Submission 2 (the 0.761896 base ensemble)
out = subprocess.check_output(["git", "show", "d6b910f:submissions/sub_hurdle_ensemble_weighted.csv"])
df = pd.read_csv(io.BytesIO(out))

ids = df["ID"]
share = df["share_added_vessel"].values
score = df["score_added_vessel"].values

print("Sub 2 baseline:")
print(f"  Share mean: {np.mean(share):.4f}, Score mean: {np.mean(score):.4f}")

# Generate a grid of precision-calibrated submissions:
# 1. Zero threshold at 45% (top 55% positive), mean = 0.080
thresh_45 = np.percentile(score, 45)
share_45 = np.where(score > thresh_45, share, 0.0)
share_45_m08 = share_45 * (0.0800 / np.mean(share_45))

# 2. Zero threshold at 48% (top 52% positive), mean = 0.075
thresh_48 = np.percentile(score, 48)
share_48 = np.where(score > thresh_48, share, 0.0)
share_48_m075 = share_48 * (0.0750 / np.mean(share_48))

# 3. Zero threshold at 40% (top 60% positive), mean = 0.085
thresh_40 = np.percentile(score, 40)
share_40 = np.where(score > thresh_40, share, 0.0)
share_40_m085 = share_40 * (0.0850 / np.mean(share_40))

# Save all three
p1 = ROOT / "submissions/sub_calib_zeros45_mean080.csv"
p2 = ROOT / "submissions/sub_calib_zeros48_mean075.csv"
p3 = ROOT / "submissions/sub_calib_zeros40_mean085.csv"

save_submission(ids, share_45_m08, score, output_path=str(p1))
save_submission(ids, share_48_m075, score, output_path=str(p2))
save_submission(ids, share_40_m085, score, output_path=str(p3))

print("\nGrid of precision-calibrated submissions created!")
