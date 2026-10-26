import sys
sys.path.insert(0, ".")
import numpy as np
import pandas as pd
from scripts.match_stations import assign_stations
from src.utils import save_submission

test = pd.read_csv("data/raw/Test.csv")
test_ids = test["ID"].values

# Load v3d predictions (trained on 200,000 VTUAD windows)
p_v3d = np.load("oof/test_vtuad_lgb_v3d.npy")

# Assign stations to test
te_stations, te_dists = assign_stations(test)
test["station"] = te_stations

print("Test stations breakdown:")
print(test["station"].value_counts())

# Let's inspect p_v3d by station
for st in test["station"].unique():
    idx = test["station"] == st
    print(f"Station {st:18s} (N={np.sum(idx):3d}) | raw v3d mean: {np.mean(p_v3d[idx]):.4f}, median: {np.median(p_v3d[idx]):.4f}")

# Station zero priors from Train.csv:
# 01_Richards_Bay: 51.4% zeros
# 07_St_Francis  : 41.7% zeros
# 06_Riy_Banks   :  5.8% zeros
station_zero_pct = {
    "01_Richards_Bay": 40.0,
    "07_St_Francis": 30.0,
    "06_Riy_Banks": 5.0,
    "13_Saldhana_Bay": 80.0
}

# Per-station zero gating:
gated_v3d = np.zeros_like(p_v3d)
for st, pct in station_zero_pct.items():
    idx = (test["station"] == st).values
    if np.sum(idx) == 0:
        continue
    th = np.percentile(p_v3d[idx], pct)
    gated_v3d[idx] = np.where(p_v3d[idx] > th, p_v3d[idx], 0.0)

print(f"\nOverall gated zeros %: {np.mean(gated_v3d == 0)*100:.1f}%")

# Calibrate to exact vertex mean 0.1033
calib_v3d = gated_v3d * (0.1033 / np.mean(gated_v3d))

# Rank-normalized presence score for diagnostic AUC:
from scipy.stats import rankdata
prob_v3d = (rankdata(p_v3d) - 1.0) / (len(p_v3d) - 1.0) # uniformly spread in [0, 1]

save_submission(test_ids, calib_v3d, prob_v3d, output_path="submissions/sub_vtuad_station_calib_vertex103.csv")
print(f"Saved submissions/sub_vtuad_station_calib_vertex103.csv:")
print(f"  share: min={calib_v3d.min():.5f}, mean={calib_v3d.mean():.5f}, max={calib_v3d.max():.5f}, zeros={(calib_v3d==0).mean()*100:.1f}%")
print(f"  score: min={prob_v3d.min():.5f}, mean={prob_v3d.mean():.5f}, max={prob_v3d.max():.5f}")
