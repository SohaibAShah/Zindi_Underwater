import numpy as np

oof = np.load("oof/oof_vtuad_lgb_v3d.npy")
print("oof_vtuad_lgb_v3d shape:", oof.shape)
print("oof min:", np.min(oof), "max:", np.max(oof), "mean:", np.mean(oof), "std:", np.std(oof))
print("oof zeros (< 1e-4):", np.mean(oof < 1e-4) * 100, "%")
