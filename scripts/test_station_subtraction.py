import sys
sys.path.insert(0, ".")
import pandas as pd
import numpy as np
from sklearn.metrics import root_mean_squared_error, roc_auc_score

# Load train and matched stations
train = pd.read_csv("data/raw/Train.csv")
y_share = train["share_added_vessel"].values
y_bin = (y_share > 0).astype(int)

# Load scripts/match_stations.py results
from scripts.match_stations import assign_stations, station_profiles

tr_stations, tr_dists = assign_stations(train)
train["station"] = tr_stations

print(f"Station distribution in Train:\n{train['station'].value_counts()}")

# For each station, compute the quiet floor (e.g. 10th percentile or station mean)
station_floors_lin = {}
for st_name, prof in station_profiles.items():
    station_floors_lin[st_name] = 10 ** (prof["mean"] / 10)

# Compute station-calibrated physical excess share
tol_cols = [c for c in train.columns if "TOL" in c]
X = train[tol_cols].values.reshape(-1, 15, 25)
E_tot = 10 ** (np.clip(X, 20, 160) / 10)

excess_shares = []
for i in range(len(train)):
    st = tr_stations[i]
    st_floor = station_floors_lin[st] # (25,)
    
    # Per-window excess: clip(E - st_floor, 0)
    # Also compare with window's own min
    win_min = np.nanpercentile(E_tot[i], 10, axis=0) # (25,)
    # Optimal baseline floor: min between station mean and window quietest minute
    effective_floor = np.minimum(st_floor, win_min)[None, :] # (1, 25)
    
    e_excess = np.maximum(0.0, E_tot[i] - effective_floor)
    tot_win = np.nansum(E_tot[i])
    ex_win = np.nansum(e_excess)
    
    excess_shares.append(ex_win / (tot_win + 1e-12))

excess_shares = np.array(excess_shares)

print("\n--- Physical Station-Subtracted Share vs True Target ---")
print(f"Pearson Correlation : {np.corrcoef(excess_shares, y_share)[0, 1]:.5f}")
from scipy.stats import spearmanr
print(f"Spearman Correlation: {spearmanr(excess_shares, y_share)[0]:.5f}")

# Presence AUC of excess share alone:
auc_phys = roc_auc_score(y_bin, excess_shares)
print(f"ROC-AUC on Vessel Presence (Physical Excess Alone): {auc_phys:.5f}")
