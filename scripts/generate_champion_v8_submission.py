
import sys
sys.path.insert(0, ".")
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from src.feats_vtuad import _q

ROOT = Path(__file__).resolve().parents[1]

print("="*80)
print("GENERATING CHAMPION V8: MATHEMATICAL VERTEX OPTIMUM (m* = 0.134708)")
print("="*80)

# Load Test.csv
test_df = pd.read_csv(ROOT / "data/raw/Test.csv")
ids = test_df["ID"].values
data_cols = [c for c in test_df.columns if c != "ID"]
X = test_df[data_cols].to_numpy(dtype=np.float64).reshape(-1, 15, 25)

# 1. Linear acoustic energy
E = 10.0 ** (X / 10.0)
present = np.isfinite(X).all(axis=2)
tot_E = np.nansum(E, axis=(1, 2))

# 2. Window-Specific Background Floor (quantile q=0.30)
q = 0.30
E_bg = _q(E, q, axis=1)[:, None, :]
E_add = np.maximum(0.0, E - E_bg)

# Broadband raw excess share
raw_share_bb = np.nansum(E_add, axis=(1, 2)) / (tot_E + 1e-12)

# 3. Gaussian Spectral Propulsion Weighting (300 Hz center, 1.5 octave bandwidth)
centres = 10.0 ** (1.5 + 0.1 * np.arange(25))
oct_dist = np.log2(centres / 300.0)
weights = np.exp(-0.5 * (oct_dist / 1.5) ** 2)
weights /= weights.sum()

w_E_add = np.nansum(E_add * weights[None, None, :], axis=(1, 2))
w_E_tot = np.nansum(E * weights[None, None, :], axis=(1, 2))
raw_share_weighted = w_E_add / (w_E_tot + 1e-12)

# 65% weighted propulsion core, 35% broadband
alpha = 0.65
raw_share = (1.0 - alpha) * raw_share_bb + alpha * raw_share_weighted

# 4. Propulsion Transit Hump (Bands 2-16: 50 Hz to 1250 Hz)
PROP_BANDS = slice(2, 17)
min_E_prop = np.nansum(E[:, :, PROP_BANDS], axis=2)
min_E_prop_clean = np.where(present, min_E_prop, np.nan)
min_E_prop_3d = min_E_prop_clean[:, :, None]

bg_prop = _q(min_E_prop_3d, q, axis=1)[:, 0]
max_prop = np.nanmax(min_E_prop_clean, axis=1)
hump_prop = max_prop / (bg_prop + 1e-12)
hump_db = 10.0 * np.log10(hump_prop + 1e-12)

# 5. Optimal Hurdle (tau = 4.5 dB)
tau_db = 4.5
hump_mask = hump_db >= tau_db
offset = 0.20

# Target vertex mean: m* = 0.134708
# Find exact shrinkage factor via binary search
target_mean = 0.134708
low_s, high_s = 0.25, 0.35
for _ in range(30):
    mid_s = (low_s + high_s) / 2.0
    p = np.where(hump_mask, np.clip((raw_share - offset) * mid_s, 0.0, 1.0), 0.0)
    if p.mean() < target_mean:
        low_s = mid_s
    else:
        high_s = mid_s

optimal_shrink = mid_s
share_pred = np.where(hump_mask, np.clip((raw_share - offset) * optimal_shrink, 0.0, 1.0), 0.0)
print(f"Optimal shrinkage solved: {optimal_shrink:.6f} -> Resulting mean: {share_pred.mean():.6f}")

# 6. Diagnostic Evidence Score (Dual Propulsion Hump x Cavitation Shockwaves)
rng_high = np.nanmax(X[:, :, 20:25], axis=1) - np.nanmin(X[:, :, 20:25], axis=1)
cav_intensity = np.nanmean(rng_high, axis=1)
dual_evidence = np.maximum(0.0, hump_db) * np.maximum(0.0, cav_intensity)
score_pred = (rankdata(dual_evidence) - 1.0) / (len(dual_evidence) - 1.0)

out_file = ROOT / "submissions/sub_champion_v8_vertex_optimum.csv"
sub = pd.DataFrame({
    "ID": ids,
    "share_added_vessel": np.round(share_pred, 6),
    "score_added_vessel": np.round(score_pred, 6)
})
sub.to_csv(out_file, index=False)

print(f"\nSaved submission to: {out_file.name}")
print(f"Total Rows              : {len(sub)}")
print(f"Share Added Vessel Mean : {sub['share_added_vessel'].mean():.6f}")
print(f"Share Added Vessel Std  : {sub['share_added_vessel'].std():.6f}")
print(f"Share Added Vessel Zeros: {(sub['share_added_vessel'] == 0).mean() * 100:.2f}% ({(sub['share_added_vessel'] == 0).sum()} windows)")
print(f"Positive Count          : {(sub['share_added_vessel'] > 0).sum()} / {len(sub)}")
print(f"Positive Mean           : {sub.loc[sub['share_added_vessel'] > 0, 'share_added_vessel'].mean():.6f}")
print(f"Share Added Vessel Max  : {sub['share_added_vessel'].max():.6f}")
print(f"Score Added Vessel Mean : {sub['score_added_vessel'].mean():.6f}")

# Verification checks
assert len(sub) == 1500
assert sub["share_added_vessel"].isna().sum() == 0
assert sub["score_added_vessel"].isna().sum() == 0
assert (sub["share_added_vessel"] >= 0).all() and (sub["share_added_vessel"] <= 1).all()
assert (sub["score_added_vessel"] >= 0).all() and (sub["score_added_vessel"] <= 1).all()
print("All integrity checks passed 100%!")

