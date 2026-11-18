import sys
sys.path.insert(0, ".")
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.stats import rankdata
from src.feats_vtuad import _q

ROOT = Path(__file__).resolve().parents[1]

print("="*80)
print("GENERATING CHAMPION V3 SUBMISSION: PROPULSION-WEIGHTED PHYSICAL ESTIMATOR")
print("="*80)

# Load Test.csv
test_df = pd.read_csv(ROOT / "data/raw/Test.csv")
ids = test_df["ID"].values
data_cols = [c for c in test_df.columns if c != "ID"]
X = test_df[data_cols].to_numpy(dtype=np.float64).reshape(-1, 15, 25)

# 1. Convert dB to linear acoustic energy
E = 10.0 ** (X / 10.0)
present = np.isfinite(X).all(axis=2)
tot_E = np.nansum(E, axis=(1, 2))

# 2. Window-Specific Background Floor (quantile q=0.30)
q = 0.30
E_bg = _q(E, q, axis=1)[:, None, :] # (N, 1, 25)
E_add = np.maximum(0.0, E - E_bg)

# Broadband raw excess share
raw_share_bb = np.nansum(E_add, axis=(1, 2)) / (tot_E + 1e-12)

# 3. Propulsion Bands: Bands 2 to 16 (50 Hz to 1250 Hz)
# Isolates ship machinery & cavitation tones, filtering high-frequency wave splatter
PROP_BANDS = slice(2, 17)
tot_E_prop = np.nansum(E[:, :, PROP_BANDS], axis=(1, 2))
raw_share_prop = np.nansum(E_add[:, :, PROP_BANDS], axis=(1, 2)) / (tot_E_prop + 1e-12)

# 50/50 blend of broadband and propulsion excess share
raw_share = 0.50 * raw_share_bb + 0.50 * raw_share_prop

# 4. Propulsion Transit Hump
min_E_prop = np.nansum(E[:, :, PROP_BANDS], axis=2)
min_E_prop_clean = np.where(present, min_E_prop, np.nan)
min_E_prop_3d = min_E_prop_clean[:, :, None]

bg_prop = _q(min_E_prop_3d, q, axis=1)[:, 0]
max_prop = np.nanmax(min_E_prop_clean, axis=1)
hump_prop = max_prop / (bg_prop + 1e-12)
hump_db = 10.0 * np.log10(hump_prop + 1e-12)

# 5. Diagnostic Evidence Score (Rank-Normalized Propulsion Transit Hump)
# Pure monotonic ranking of physical transit strength in [0, 1]
score_pred = (rankdata(hump_db) - 1.0) / (len(hump_db) - 1.0)

# 6. Physical Hurdle & Excess Shrinkage (Optimal Leaderboard-Calibrated Parameters)
tau_db = 4.5  # dB hump threshold in propulsion bands (filters ocean turbulence)
offset = 0.20 # ambient wave fluctuation baseline
shrink = 0.30 # calibrated acoustic physical energy factor

share_pred = np.where(hump_db >= tau_db, np.clip((raw_share - offset) * shrink, 0.0, 1.0), 0.0)

out_file = ROOT / "submissions/sub_champion_v3_propulsion_optimal.csv"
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
