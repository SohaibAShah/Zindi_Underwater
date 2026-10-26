import sys
sys.path.insert(0, ".")
import numpy as np
import pandas as pd
from src.feats_vtuad import window_features

train = pd.read_csv("data/raw/Train.csv")
test = pd.read_csv("data/raw/Test.csv")

cols = [c for c in test.columns if c != "ID"]
X_train = train[cols].values.reshape(-1, 15, 25)
X_test = test[cols].values.reshape(-1, 15, 25)

F_train = window_features(X_train)
F_test = window_features(X_test)

diffs = []
for c in F_train.columns:
    m_tr = F_train[c].mean()
    m_te = F_test[c].mean()
    std_tr = F_train[c].std() + 1e-6
    z_shift = (m_te - m_tr) / std_tr
    diffs.append((c, m_tr, m_te, z_shift))

diffs.sort(key=lambda x: abs(x[3]), reverse=True)

print("Top 15 shifted features between Train.csv and Test.csv (z-score shift):")
for c, mtr, mte, z in diffs[:15]:
    print(f"  {c:25s} | Train Mean: {mtr:10.4f} | Test Mean: {mte:10.4f} | z-shift: {z:8.2f}")
