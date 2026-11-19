import numpy as np

oof = np.load("oof/oof_vtuad_lgb_v3d.npy")
print("OOF shape:", oof.shape)
print(f"OOF min: {oof.min():.4f}, mean: {oof.mean():.4f}, max: {oof.max():.4f}, std: {oof.std():.4f}")
print(f"OOF zeros %: {(oof == 0).mean() * 100:.2f}%")
