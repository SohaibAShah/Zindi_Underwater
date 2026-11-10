import sys
sys.path.insert(0, ".")
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from src.feats_vtuad import _q

ROOT = Path(__file__).resolve().parents[1]

print("--- Running Pure Label-Free Physical Estimator on Test.csv ---")
test_df = pd.read_csv(ROOT / "data/raw/Test.csv")
print(f"Loaded Test.csv with {len(test_df)} rows.")

ids = test_df["ID"].values
data_cols = [c for c in test_df.columns if c != "ID"]
X = test_df[data_cols].to_numpy(dtype=np.float64).reshape(-1, 15, 25)

# Convert to linear energy
E = 10.0 ** (X / 10.0)
present = np.isfinite(X).all(axis=2)
tot_E = np.nansum(E, axis=(1, 2))

# 1. Background Estimation per band at quantile q=0.30
q = 0.30
E_bg = _q(E, q, axis=1)[:, None, :] # (N, 1, 25)
E_add = np.maximum(0.0, E - E_bg)
raw_share = np.nansum(E_add, axis=(1, 2)) / (tot_E + 1e-12)

# 2. Ship Propulsion Bands (bands 3-15: 63 Hz to 1000 Hz) Hump & Cavitation Co-movement
SHIP_BANDS = slice(3, 16)
min_E_ship = np.nansum(E[:, :, SHIP_BANDS], axis=2)
min_E_ship_clean = np.where(present, min_E_ship, np.nan)
min_E_ship_3d = min_E_ship_clean[:, :, None]

bg_ship = _q(min_E_ship_3d, q, axis=1)[:, 0]
max_ship = np.nanmax(min_E_ship_clean, axis=1)
hump_ratio = max_ship / (bg_ship + 1e-12)
hump_db = 10.0 * np.log10(hump_ratio + 1e-12)

Xc = X - np.nanmedian(X, axis=1, keepdims=True)
ship_env = np.nanmean(Xc[:, :, SHIP_BANDS], axis=2, keepdims=True)
num = np.nansum(Xc * ship_env, axis=1)
den = np.sqrt(np.nansum(Xc ** 2, axis=1) * np.nansum(ship_env ** 2, axis=1) + 1e-12)
corr = num / den
co_move = np.nanmean(corr[:, SHIP_BANDS], axis=1)

# Diagnostic detection evidence score
evidence = np.log10(np.maximum(1.0, hump_ratio)) * np.maximum(0.0, co_move)
score_pred = (rankdata(evidence) - 1.0) / (len(evidence) - 1.0)

# Physical Hurdle and Shrinkage
tau_db = 2.0 # dB threshold
offset = 0.20 # ambient fluctuation baseline
shrink = 0.35 # physical excess calibration

share_pred = np.where(hump_db >= tau_db, np.clip((raw_share - offset) * shrink, 0.0, 1.0), 0.0)

sub = pd.DataFrame({
    "ID": ids,
    "share_added_vessel": np.round(share_pred, 6),
    "score_added_vessel": np.round(score_pred, 6)
})

out_path = ROOT / "submissions/sub_label_free_physical_v1.csv"
sub.to_csv(out_path, index=False)
print(f"Saved submission to: {out_path}")
print(f"Share Added Vessel Mean : {sub['share_added_vessel'].mean():.4f}")
print(f"Zeros Percentage        : {(sub['share_added_vessel'] == 0).mean() * 100:.1f}%")
print(f"Score Added Vessel Mean : {sub['score_added_vessel'].mean():.4f}")
print("Done.")
