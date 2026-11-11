import sys
sys.path.insert(0, ".")
from pathlib import Path
import numpy as np
import pandas as pd
from src.feats_vtuad import window_features

ROOT = Path(__file__).resolve().parents[1]

d = np.load(ROOT / "data/processed/synth/synth_s2.npz", allow_pickle=False)
X_syn = d["X"][:10000].astype(np.float64)
y_syn = d["y"][:10000].astype(np.float64)

test_df = pd.read_csv(ROOT / "data/raw/Test.csv")
X_tst = test_df[[c for c in test_df.columns if c != "ID"]].to_numpy(dtype=np.float64).reshape(-1, 15, 25)

F_syn = window_features(X_syn)
F_tst = window_features(X_tst)

neg_syn = F_syn[y_syn == 0]
pos_syn = F_syn[y_syn > 0]

print(f"Synth Negative Windows count: {len(neg_syn)}")
print(f"Synth Positive Windows count: {len(pos_syn)}")

for f in ["peak_b10", "range_b10", "env_range", "excess_share_p10", "band_corr_mean"]:
    print(f"\nFeature: {f}")
    print(f"  Synth Neg (y=0): mean={neg_syn[f].mean():.3f}, std={neg_syn[f].std():.3f}, 90th={np.percentile(neg_syn[f], 90):.3f}")
    print(f"  Synth Pos (y>0): mean={pos_syn[f].mean():.3f}, std={pos_syn[f].std():.3f}, 90th={np.percentile(pos_syn[f], 90):.3f}")
    print(f"  Test.csv       : mean={F_tst[f].mean():.3f}, std={F_tst[f].std():.3f}, 90th={np.percentile(F_tst[f], 90):.3f}")
