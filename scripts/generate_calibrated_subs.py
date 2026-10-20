import sys
sys.path.insert(0, ".")
import pandas as pd
import numpy as np
import subprocess
import io
from pathlib import Path
from src.utils import save_submission

ROOT = Path(__file__).resolve().parents[1]

# Load Submission 2 from Git (the 0.761896 model)
out = subprocess.check_output(["git", "show", "d6b910f:submissions/sub_hurdle_ensemble_weighted.csv"])
df = pd.read_csv(io.BytesIO(out))

ids = df["ID"]
share = df["share_added_vessel"].values
score = df["score_added_vessel"].values

# Threshold at 35th percentile of score
thresh_35 = np.percentile(score, 35)
share_thresh = np.where(score > thresh_35, share, 0.0)

# Calibrate to Target Mean = 0.1000
scale_factor_10 = 0.1000 / np.mean(share_thresh)
share_10 = share_thresh * scale_factor_10

# Calibrate to Target Mean = 0.1150
scale_factor_115 = 0.1150 / np.mean(share_thresh)
share_115 = share_thresh * scale_factor_115

# Save Option B (Target Mean = 0.1000, 35% zeros) - PRIMARY
path_10 = ROOT / "submissions/sub_calibrated_target10.csv"
save_submission(ids, share_10, score, output_path=str(path_10))

# Save Option C (Target Mean = 0.1150, 35% zeros) - SECONDARY
path_115 = ROOT / "submissions/sub_calibrated_target115.csv"
save_submission(ids, share_115, score, output_path=str(path_115))

print("\nCalibrated submissions generated successfully!")
