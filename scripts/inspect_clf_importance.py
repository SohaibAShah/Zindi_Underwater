import sys
sys.path.insert(0, ".")
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from src.feats_vtuad import window_features

ROOT = Path(__file__).resolve().parents[1]

test_df = pd.read_csv(ROOT / "data/raw/Test.csv")
X_tst = test_df[[c for c in test_df.columns if c != "ID"]].to_numpy(dtype=np.float64).reshape(-1, 15, 25)

d = np.load(ROOT / "data/processed/synth/synth_s2.npz", allow_pickle=False)
N = 25000
X_syn = d["X"][:N].astype(np.float64)
y_syn = d["y"][:N].astype(np.float64)
y_bin = (y_syn > 0).astype(int)

F_tst = window_features(X_tst)
F_syn = window_features(X_syn)

high_cols = [c for c in F_syn.columns if any(f"b{b:02d}" in c for b in range(16, 25)) or "high" in c]
clean_cols = [c for c in F_syn.columns if c not in high_cols]

clf = lgb.LGBMClassifier(objective="binary", learning_rate=0.05, num_leaves=31, random_state=42, n_estimators=100)
clf.fit(F_syn[clean_cols], y_bin)

imp = pd.Series(clf.feature_importances_, index=clean_cols).sort_values(ascending=False)
print("Top 15 Most Important Features in Classifier:")
print(imp.head(15))

print("\nValue distributions of top 5 features:")
for f in imp.head(5).index:
    print(f"\nFeature: {f}")
    print(f"  Synth: mean={F_syn[f].mean():.3f}, std={F_syn[f].std():.3f}, min={F_syn[f].min():.3f}, max={F_syn[f].max():.3f}")
    print(f"  Test : mean={F_tst[f].mean():.3f}, std={F_tst[f].std():.3f}, min={F_tst[f].min():.3f}, max={F_tst[f].max():.3f}")
