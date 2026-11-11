import sys
sys.path.insert(0, ".")
from pathlib import Path
import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parents[1]
sub = pd.read_csv(ROOT / "submissions/sub_label_free_physical_v2_optimal.csv")
print(sub.head(20))
print(sub.describe())
print("Number of unique values in score_added_vessel:", sub["score_added_vessel"].nunique())
print("Value counts of 0 or min in score_added_vessel:", (sub["score_added_vessel"] == sub["score_added_vessel"].min()).sum())
