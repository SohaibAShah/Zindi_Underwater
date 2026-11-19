import numpy as np
import pandas as pd

pt = np.load("oof/test_vtuad_lgb_v3d.npy")
v3 = pd.read_csv("submissions/sub_champion_v3_propulsion_optimal.csv")
s3 = v3["share_added_vessel"].values

print("=== VTUAD LightGBM V3D Test Predictions ===")
print(f"Min: {pt.min():.4f}, Mean: {pt.mean():.4f}, Max: {pt.max():.4f}, Std: {pt.std():.4f}")
print(f"Correlation with Champion V3 share: {np.corrcoef(pt, s3)[0, 1]:.5f}")
from scipy.stats import spearmanr
print(f"Spearman rank correlation with Champion V3 share: {spearmanr(pt, s3)[0]:.5f}")

# Check correlation with Champion V4 diagnostic score
v4 = pd.read_csv("submissions/sub_champion_v4_dual_physics.csv")
sc4 = v4["score_added_vessel"].values
print(f"Spearman rank correlation with Champion V4 diagnostic score: {spearmanr(pt, sc4)[0]:.5f}")
