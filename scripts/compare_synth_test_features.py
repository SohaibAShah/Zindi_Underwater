import sys
sys.path.insert(0, ".")
import numpy as np
import pandas as pd
from src.feats_vtuad import window_features

d = np.load("data/processed/synth/synth_s2.npz")
X_synth = d["X"][:5000] # sample 5000

test = pd.read_csv("data/raw/Test.csv")
cols = [c for c in test.columns if c != "ID"]
X_test = test[cols].values.reshape(-1, 15, 25)

F_synth = window_features(X_synth)
F_test = window_features(X_test)

print(f"Features count: {F_synth.shape[1]}")

diffs = []
for c in F_synth.columns:
    m_syn = F_synth[c].mean()
    m_tst = F_test[c].mean()
    std_syn = F_synth[c].std() + 1e-6
    z_shift = (m_tst - m_syn) / std_syn
    diffs.append((c, m_syn, m_tst, z_shift))

diffs.sort(key=lambda x: abs(x[3]), reverse=True)

print("Top 15 shifted features between Synth and Test (z-score shift):")
for c, ms, mt, z in diffs[:15]:
    print(f"  {c:25s} | Synth Mean: {ms:10.4f} | Test Mean: {mt:10.4f} | z-shift: {z:8.2f}")
