import pandas as pd
import numpy as np

test = pd.read_csv("data/raw/Test.csv")
acoustic_cols = [c for c in test.columns if c != "ID"]
X = test[acoustic_cols].values.reshape(-1, 15, 25)

# Convert to linear energy
lin = np.power(10.0, (np.clip(X, 20.0, 160.0) - 60.0) / 10.0)

print(f"Total test windows: {len(test)}")

# For each percentile p in [5, 10, 15, 20, 25, 30, 40, 50]
# Calculate excess energy share
for p in [5, 10, 15, 20, 25, 30, 40, 50]:
    floor = np.nanpercentile(lin, p, axis=1, keepdims=True) # shape (1500, 1, 25)
    excess = np.maximum(0.0, lin - floor)
    total_excess = np.nansum(excess, axis=(1, 2))
    total_energy = np.nansum(lin, axis=(1, 2))
    share = total_excess / (total_energy + 1e-12)
    
    print(f"Floor p={p:02d}%: mean_share = {np.mean(share):.4f}, median = {np.median(share):.4f}, std = {np.std(share):.4f}, min = {np.min(share):.4f}, max = {np.max(share):.4f}")
