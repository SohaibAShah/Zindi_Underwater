import sys
sys.path.insert(0, ".")
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from src.feats_vtuad import window_features, _q

ROOT = Path(__file__).resolve().parents[1]

print("Loading test and synth sample...")
test_df = pd.read_csv(ROOT / "data/raw/Test.csv")
X_tst = test_df[[c for c in test_df.columns if c != "ID"]].to_numpy(dtype=np.float64).reshape(-1, 15, 25)

d = np.load(ROOT / "data/processed/synth/synth_s2.npz", allow_pickle=False)
X_syn = d["X"][:5000].astype(np.float64)
y_syn = d["y"][:5000].astype(np.float64)

F_tst = window_features(X_tst)
F_syn = window_features(X_syn)

# Find top shifted features between Synth and Test by Kolmogorov-Smirnov or z-difference
mean_syn = F_syn.mean()
std_syn = F_syn.std() + 1e-12
mean_tst = F_tst.mean()

shift = (mean_tst - mean_syn).abs() / std_syn
shift_sorted = shift.sort_values(ascending=False)

print("\n--- TOP 20 SHIFTED FEATURES (Synth vs Test) ---")
for col in shift_sorted.head(20).index:
    print(f"{col:25s}: Synth Mean={mean_syn[col]:8.3f} (std={std_syn[col]:6.3f}) | Test Mean={mean_tst[col]:8.3f} | Shift Z={shift_sorted[col]:6.2f}")
