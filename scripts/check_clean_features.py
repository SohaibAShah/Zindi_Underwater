import sys
sys.path.insert(0, ".")
from pathlib import Path
import numpy as np
import pandas as pd
from src.feats_vtuad import window_features

ROOT = Path(__file__).resolve().parents[1]
test_df = pd.read_csv(ROOT / "data/raw/Test.csv")
X_tst = test_df[[c for c in test_df.columns if c != "ID"]].to_numpy(dtype=np.float64).reshape(-1, 15, 25)
F = window_features(X_tst[:10])

# List columns that reference high bands or band indices >= 16
high_cols = [c for c in F.columns if any(f"b{b:02d}" in c for b in range(16, 25)) or "high" in c]
clean_cols = [c for c in F.columns if c not in high_cols]

print(f"Total features: {len(F.columns)}")
print(f"High-frequency shifted features removed: {len(high_cols)}")
print(f"Clean low/mid physical features retained: {len(clean_cols)}")
print("\nSample retained features:")
print(clean_cols[:30])
