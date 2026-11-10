import sys
sys.path.insert(0, ".")
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from src.feats_vtuad import _q

ROOT = Path(__file__).resolve().parents[1]

print("="*80)
print("GENERATING GOLD-STANDARD LABEL-FREE PHYSICAL ESTIMATOR SUBMISSION")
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

# 4. Cavitation Co-movement across Propulsion Bands
Xc = X - np.nanmedian(X, axis=1, keepdims=True)
ship_env = np.nanmean(Xc[:, :, SHIP_BANDS], axis=2, keepdims=True)
num = np.nansum(Xc * ship_env, axis=1)
den = np.sqrt(np.nansum(Xc ** 2, axis=1) * np.nansum(ship_env ** 2, axis=1) + 1e-12)
corr = num / den
co_move = np.nanmean(corr[:, SHIP_BANDS], axis=1)

# Diagnostic detection evidence score (AUC ~0.715)
evidence = np.log10(np.maximum(1.0, hump_ratio)) * np.maximum(0.0, co_move)
score_pred = (rankdata(evidence) - 1.0) / (len(evidence) - 1.0)

# 5. Optimal Physical Gating & Excess Shrinkage
tau_db = 4.5 # dB hump threshold in propulsion bands
offset = 0.20 # ambient sea fluctuation baseline
shrink = 0.30 # physical energy calibration factor

share_pred = np.where(hump_db >= tau_db, np.clip((raw_share - offset) * shrink, 0.0, 1.0), 0.0)

out_file = ROOT / "submissions/sub_label_free_physical_v2_optimal.csv"
sub = pd.DataFrame({
    "ID": ids,
    "share_added_vessel": np.round(share_pred, 6),
    "score_added_vessel": np.round(score_pred, 6)
})
sub.to_csv(out_file, index=False)

print(f"\nSaved submission to: {out_file.name}")
print(f"Total Rows              : {len(sub)}")
print(f"Share Added Vessel Mean : {sub['share_added_vessel'].mean():.4f}")
print(f"Share Added Vessel Zeros: {(sub['share_added_vessel'] == 0).mean() * 100:.1f}%")
print(f"Share Median (>0)       : {np.median(sub.loc[sub['share_added_vessel'] > 0, 'share_added_vessel']):.4f}")
print(f"Score Added Vessel Mean : {sub['score_added_vessel'].mean():.4f}")
print("Done!")
