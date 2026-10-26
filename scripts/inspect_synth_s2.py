import numpy as np

d = np.load("data/processed/synth/synth_s2.npz")
print("Keys in synth_s2.npz:", d.files)
for k in d.files:
    arr = d[k]
    print(f"  {k:15s} shape={arr.shape}, dtype={arr.dtype}")

y = d["y"]
print("\ny statistics:")
print("  min:", np.min(y), "max:", np.max(y), "mean:", np.mean(y))
print("  zeros:", np.mean(y == 0) * 100, "%")
print("  quantiles:", np.percentile(y, [0, 25, 30, 50, 75, 90, 100]))

st = d["station"]
unique_st, counts = np.unique(st, return_counts=True)
print("\nStations in synth_s2:")
for s, c in zip(unique_st, counts):
    print(f"  {s:20s}: {c} windows")
