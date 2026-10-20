import sys
import os
import glob
from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]

# Find submission file to verify
if len(sys.argv) > 1:
    sub_path = Path(sys.argv[1])
else:
    # Default to primary or most recent in submissions/
    candidates = list(Path(ROOT / "submissions").glob("*.csv"))
    if not candidates:
        print("No submission CSV files found in submissions/ to verify.")
        sys.exit(0)
    # Prefer ensemble or latest
    favored = [c for c in candidates if "ensemble" in c.name or "lgb" in c.name]
    sub_path = favored[0] if favored else candidates[0]

print(f"Verifying submission file: {sub_path.name}")
sub = pd.read_csv(sub_path)

expected_cols = ["ID", "share_added_vessel", "score_added_vessel"]
assert list(sub.columns) == expected_cols, f"Columns mismatch! Expected {expected_cols}, got {list(sub.columns)}"

test_file = ROOT / "data/raw/Test.csv"
if test_file.exists():
    test = pd.read_csv(test_file)
    assert len(sub) == len(test), f"Row count mismatch! Expected {len(test)}, got {len(sub)}"
    assert (sub["ID"].values == test["ID"].values).all(), "ID sequence mismatch!"
else:
    print(f"Note: data/raw/Test.csv not found, verifying {len(sub)} rows without reference file.")

assert not sub["share_added_vessel"].isnull().any(), "share_added_vessel contains nulls!"
assert not sub["score_added_vessel"].isnull().any(), "score_added_vessel contains nulls!"

assert sub["share_added_vessel"].min() >= 0.0 and sub["share_added_vessel"].max() <= 1.0, "share_added_vessel outside [0, 1]!"
assert sub["score_added_vessel"].min() >= 0.0 and sub["score_added_vessel"].max() <= 1.0, "score_added_vessel outside [0, 1]!"

print("=" * 64)
print(" SUBMISSION INTEGRITY VERIFICATION: 100% SUCCESS")
print("=" * 64)
print(f"File             : {sub_path.name}")
print(f"Total Rows       : {len(sub):,}")
print(f"Columns          : {list(sub.columns)}")
print("-" * 64)
print("share_added_vessel (Leaderboard Target: 1 - RMSE):")
print(f"  Min            : {sub['share_added_vessel'].min():.6f}")
print(f"  Mean           : {sub['share_added_vessel'].mean():.6f}")
print(f"  Max            : {sub['share_added_vessel'].max():.6f}")
print(f"  Median         : {sub['share_added_vessel'].median():.6f}")
print(f"  10th Pctile    : {np.percentile(sub['share_added_vessel'], 10):.6f}")
print(f"  90th Pctile    : {np.percentile(sub['share_added_vessel'], 90):.6f}")
print("-" * 64)
print("score_added_vessel (Diagnostic Target: ROC-AUC):")
print(f"  Min            : {sub['score_added_vessel'].min():.6f}")
print(f"  Mean           : {sub['score_added_vessel'].mean():.6f}")
print(f"  Max            : {sub['score_added_vessel'].max():.6f}")
print("=" * 64)
print("Sample First 5 Rows:")
print(sub.head(5))
