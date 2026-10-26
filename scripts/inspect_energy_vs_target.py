import sys
sys.path.insert(0, ".")
import pandas as pd
import numpy as np

train = pd.read_csv("data/raw/Train.csv")
y_share = train["share_added_vessel"].values
y_bin = (y_share > 0).astype(int)

tol_cols = [c for c in train.columns if "TOL" in c]
X = train[tol_cols].values.reshape(-1, 15, 25)
E_tot = 10 ** (np.clip(X, 20, 160) / 10)
tot_energy = np.nansum(E_tot, axis=(1, 2))

print("Total energy vs y_share:")
print("  Correlation:", np.corrcoef(tot_energy, y_share)[0, 1])

# Look at zero share vs positive share windows
print("\nZero share windows (N =", np.sum(y_share == 0), "):")
print("  Total energy mean:", np.mean(tot_energy[y_share == 0]))
print("  Total energy med :", np.median(tot_energy[y_share == 0]))

print("\nPositive share windows (N =", np.sum(y_share > 0), "):")
print("  Total energy mean:", np.mean(tot_energy[y_share > 0]))
print("  Total energy med :", np.median(tot_energy[y_share > 0]))

# By station:
from scripts.match_stations import assign_stations
tr_stations, _ = assign_stations(train)
train["station"] = tr_stations
train["tot_E"] = tot_energy

print("\nBy Station breakdown:")
for st in train["station"].unique():
    sub = train[train["station"] == st]
    print(f"\nStation: {st} (N={len(sub)})")
    z_sub = sub[sub["share_added_vessel"] == 0]
    p_sub = sub[sub["share_added_vessel"] > 0]
    print(f"  Zeros: {len(z_sub)} ({len(z_sub)/len(sub)*100:.1f}%) | Mean tot_E: {z_sub['tot_E'].mean():.2e}")
    print(f"  Pos  : {len(p_sub)} ({len(p_sub)/len(sub)*100:.1f}%) | Mean tot_E: {p_sub['tot_E'].mean():.2e}")
    print(f"  Mean share when positive: {p_sub['share_added_vessel'].mean():.4f}")
