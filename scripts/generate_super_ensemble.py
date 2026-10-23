import sys
sys.path.insert(0, ".")
import numpy as np
import pandas as pd
from src.utils import save_submission

test = pd.read_csv("data/raw/Test.csv")
test_ids = test["ID"].values

# Load test predictions
test_share_specnet = np.load("oof/test_share_nn.npy")
test_prob_specnet = np.load("oof/test_prob_nn.npy")

test_share_invlgb = np.load("oof/test_share_inv_lgb.npy")
test_prob_invlgb = np.load("oof/test_prob_inv_lgb.npy")

print(f"SpecNet raw test share mean: {test_share_specnet.mean():.4f}, prob mean: {test_prob_specnet.mean():.4f}")
print(f"InvLGBM raw test share mean: {test_share_invlgb.mean():.4f}, prob mean: {test_prob_invlgb.mean():.4f}")

# Blend: 65% SpecNet + 35% Invariant LightGBM
w_spec = 0.65
w_inv = 0.35

blend_share_raw = w_spec * test_share_specnet + w_inv * test_share_invlgb
blend_prob = w_spec * test_prob_specnet + w_inv * test_prob_invlgb

print(f"\nRaw Blend test share mean: {blend_share_raw.mean():.4f}, min: {blend_share_raw.min():.4f}, max: {blend_share_raw.max():.4f}")
print(f"Raw Blend test prob mean : {blend_prob.mean():.4f}, min: {blend_prob.min():.4f}, max: {blend_prob.max():.4f}")

# Vertex Calibration (m* = 0.1033) with Zero-Gating
# Let's create two versions:
# Version A: 32% zero-gated (matching our proven Sub 4 and Sub 6 zero rate)
th_32 = np.percentile(blend_prob, 32)
gated_32 = np.where(blend_prob > th_32, blend_share_raw, 0.0)
calib_32 = gated_32 * (0.1033 / np.mean(gated_32))

p_a = "submissions/sub_super_ensemble_specnet_invlgb_vertex103.csv"
save_submission(test_ids, calib_32, blend_prob, output_path=p_a)
print(f"\nSaved {p_a}:")
print(f"  share: min={calib_32.min():.5f}, mean={calib_32.mean():.5f}, max={calib_32.max():.5f}, zeros={(calib_32==0).mean()*100:.1f}%")
print(f"  score: min={blend_prob.min():.5f}, mean={blend_prob.mean():.5f}, max={blend_prob.max():.5f}")

# Version B: 50/50 blend of SpecNet + Invariant LightGBM
blend_5050_raw = 0.50 * test_share_specnet + 0.50 * test_share_invlgb
blend_5050_prob = 0.50 * test_prob_specnet + 0.50 * test_prob_invlgb
th_32_b = np.percentile(blend_5050_prob, 32)
gated_5050 = np.where(blend_5050_prob > th_32_b, blend_5050_raw, 0.0)
calib_5050 = gated_5050 * (0.1033 / np.mean(gated_5050))

p_b = "submissions/sub_super_ensemble_5050_specnet_invlgb.csv"
save_submission(test_ids, calib_5050, blend_5050_prob, output_path=p_b)
print(f"\nSaved {p_b}:")
print(f"  share: min={calib_5050.min():.5f}, mean={calib_5050.mean():.5f}, max={calib_5050.max():.5f}, zeros={(calib_5050==0).mean()*100:.1f}%")
print(f"  score: min={blend_5050_prob.min():.5f}, mean={blend_5050_prob.mean():.5f}, max={blend_5050_prob.max():.5f}")
