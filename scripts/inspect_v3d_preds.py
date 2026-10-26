import numpy as np
import pandas as pd

p = np.load("oof/test_vtuad_lgb_v3d.npy")
print("test_vtuad_lgb_v3d shape:", p.shape)
print("min:", np.min(p), "max:", np.max(p), "mean:", np.mean(p), "std:", np.std(p))
print("zeros (< 1e-4):", np.mean(p < 1e-4) * 100, "%")
print("percentiles [10, 25, 32, 50, 75, 90]:", np.percentile(p, [10, 25, 32, 50, 75, 90]))
