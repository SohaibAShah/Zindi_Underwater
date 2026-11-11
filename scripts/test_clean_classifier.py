import sys
sys.path.insert(0, ".")
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import lightgbm as lgb
from src.feats_vtuad import window_features, _q

ROOT = Path(__file__).resolve().parents[1]

print("1. Loading test and synth data...")
test_df = pd.read_csv(ROOT / "data/raw/Test.csv")
X_tst = test_df[[c for c in test_df.columns if c != "ID"]].to_numpy(dtype=np.float64).reshape(-1, 15, 25)

d = np.load(ROOT / "data/processed/synth/synth_s2.npz", allow_pickle=False)
N = 50000
X_syn = d["X"][:N].astype(np.float64)
y_syn = d["y"][:N].astype(np.float64)
stations_syn = d["station"][:N]
y_bin = (y_syn > 0).astype(int)

print("2. Extracting features...")
F_tst = window_features(X_tst)
F_syn = window_features(X_syn)

# Select ONLY clean low-frequency features (propulsion bands < 16, exclude high frequency)
high_cols = [c for c in F_syn.columns if any(f"b{b:02d}" in c for b in range(16, 25)) or "high" in c]
clean_cols = [c for c in F_syn.columns if c not in high_cols]
print(f"Using {len(clean_cols)} clean low/mid frequency features (removed {len(high_cols)} high-frequency features)")

X_tr = F_syn[clean_cols]
X_te = F_tst[clean_cols]

clf_params = {
    "objective": "binary",
    "metric": "auc",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "verbose": -1,
    "random_state": 42,
    "n_jobs": 4
}

# Train 8-fold Leave-Station-Out classifier on clean features
unique_stations = np.unique(stations_syn)
oof_probs = np.zeros(N)
test_probs = np.zeros(len(test_df))

for st in unique_stations:
    tr_idx = stations_syn != st
    va_idx = stations_syn == st
    clf = lgb.LGBMClassifier(**clf_params, n_estimators=150)
    clf.fit(X_tr.iloc[tr_idx], y_bin[tr_idx])
    oof_probs[va_idx] = clf.predict_proba(X_tr.iloc[va_idx])[:, 1]
    test_probs += clf.predict_proba(X_te)[:, 1] / len(unique_stations)

print(f"\nClean Classifier OOF AUC: {roc_auc_score(y_bin, oof_probs):.4f}")
print("Test predictions summary with CLEAN features:")
print(f"  Min   : {test_probs.min():.4f}")
print(f"  Mean  : {test_probs.mean():.4f}")
print(f"  Median: {np.median(test_probs):.4f}")
print(f"  Max   : {test_probs.max():.4f}")
print(f"  Fraction < 0.1: {(test_probs < 0.1).mean()*100:.1f}%")
print(f"  Fraction < 0.2: {(test_probs < 0.2).mean()*100:.1f}%")
print(f"  Fraction < 0.5: {(test_probs < 0.5).mean()*100:.1f}%")
print(f"  Fraction >= 0.5: {(test_probs >= 0.5).mean()*100:.1f}%")
