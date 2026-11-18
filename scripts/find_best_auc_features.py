import sys
sys.path.insert(0, ".")
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.metrics import roc_auc_score
import lightgbm as lgb
from src.feats_vtuad import window_features

ROOT = Path(__file__).resolve().parents[1]

print("Loading synth_s2.npz (50,000 windows)...")
d = np.load(ROOT / "data/processed/synth/synth_s2.npz", allow_pickle=False)
N = 50000
X = d["X"][:N].astype(np.float64)
y_true = d["y"][:N].astype(np.float64)
stations = d["station"][:N]
y_bin = (y_true > 0).astype(int)

# Extract features
F = window_features(X)

# Look at individual feature AUCs for predicting vessel addition (y_bin)
aucs = {}
for col in F.columns:
    try:
        val = F[col].values
        if np.isfinite(val).all():
            a = roc_auc_score(y_bin, val)
            aucs[col] = max(a, 1.0 - a) # unsigned AUC discrimination
    except Exception:
        pass

s_aucs = pd.Series(aucs).sort_values(ascending=False)
print("\n--- TOP 25 FEATURES BY DETECTION AUC ON REAL SA BACKGROUNDS ---")
for col, a in s_aucs.head(25).items():
    print(f"  {col:25s}: AUC = {a:.4f}")
