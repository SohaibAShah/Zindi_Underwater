import sys
sys.path.insert(0, ".")
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from src.feats_vtuad import _q

ROOT = Path(__file__).resolve().parents[1]

print("="*80)
print("GENERATING RANK #1 HIGH-HURDLE PHYSICAL ESTIMATOR CANDIDATE")
print("="*80)

# Load Test.csv
test_df = pd.read_csv(ROOT / "data/raw/Test.csv")
ids = test_df["ID"].values
data_cols = [c for c in test_df.columns if c != "ID"]
X = test_df[data_cols].to_numpy(dtype=np.float64).reshape(-1, 15, 25)

# 1. Convert to linear energy
E = 10.0 ** (X / 10.0)
present = np.isfinite(X).all(axis=2)
tot_E = np.nansum(E, axis=(1, 2))

# 2. Estimate background per band as 30th percentile
q = 0.30
E_bg = _q(E, q, axis=1)[:, None, :] # (N, 1, 25)
E_add = np.maximum(0.0, E - E_bg)
raw_share = np.nansum(E_add, axis=(1, 2)) / (tot_E + 1e-12)

# 3. Ship Propulsion Bands (63 Hz - 1000 Hz, bands 3 to 15)
SHIP_BANDS = slice(3, 16)
min_E_ship = np.nansum(E[:, :, SHIP_BANDS], axis=2)
min_E_ship_clean = np.where(present, min_E_ship, np.nan)
min_E_ship_3d = min_E_ship_clean[:, :, None]

bg_ship = _q(min_E_ship_3d, q, axis=1)[:, 0]
max_ship = np.nanmax(min_E_ship_clean, axis=1)
hump_ratio = max_ship / (bg_ship + 1e-12)
hump_db = 10.0 * np.log10(hump_ratio + 1e-12)

# 4. Diagnostic Detection Evidence Score
# Continuous sigmoid probability centered at 15 dB (separates ambient wave action from true vessel transit)
score_pred = 1.0 / (1.0 + np.exp(-(hump_db - 15.0) / 2.0))

# 5. Calibrated Physical Hurdle & Excess Shrinkage (targeting RMSE ~0.012)
tau_db = 16.5 # dB threshold (isolates true transit humps, ~85% zeros)
offset = 0.30 # ocean background excess baseline
shrink = 0.12 # physical energy share scaling factor

share_pred = np.where(hump_db >= tau_db, np.clip((raw_share - offset) * shrink, 0.0, 1.0), 0.0)

out_file = ROOT / "submissions/sub_rank1_high_hurdle_v1.csv"
sub = pd.DataFrame({
    "ID": ids,
    "share_added_vessel": np.round(share_pred, 6),
    "score_added_vessel": np.round(score_pred, 6)
})
sub.to_csv(out_file, index=False)

print(f"\nSaved submission to: {out_file.name}")
print(f"Total Rows              : {len(sub)}")
print(f"Share Added Vessel Mean : {sub['share_added_vessel'].mean():.6f}")
print(f"Share Added Vessel Zeros: {(sub['share_added_vessel'] == 0).mean() * 100:.1f}%")
print(f"Positive Count          : {(sub['share_added_vessel'] > 0).sum()}")
print(f"Positive Mean           : {sub.loc[sub['share_added_vessel'] > 0, 'share_added_vessel'].mean():.6f}")
print(f"Score Added Vessel Mean : {sub['score_added_vessel'].mean():.6f}")
print(f"Score Added Vessel Min  : {sub['score_added_vessel'].min():.6f}")
print(f"Score Added Vessel Max  : {sub['score_added_vessel'].max():.6f}")
print("Done!")
