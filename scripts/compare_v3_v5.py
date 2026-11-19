import pandas as pd
import numpy as np

v3 = pd.read_csv("submissions/sub_champion_v3_propulsion_optimal.csv")
v5 = pd.read_csv("submissions/sub_champion_v5_finetuned_physics.csv")

s3 = v3["share_added_vessel"].values
s5 = v5["share_added_vessel"].values

print("=== V3 vs V5 Comparison ===")
print(f"V3: Mean={s3.mean():.6f}, Std={s3.std():.6f}, Zeros={(s3==0).mean()*100:.2f}%, Max={s3.max():.6f}")
print(f"V5: Mean={s5.mean():.6f}, Std={s5.std():.6f}, Zeros={(s5==0).mean()*100:.2f}%, Max={s5.max():.6f}")

diff = s5 - s3
print(f"\nMean diff (V5 - V3): {diff.mean():.6f}")
print(f"MAE: {np.abs(diff).mean():.6f}")
print(f"Max diff: {np.abs(diff).max():.6f}")

# Where do they disagree on zeros?
z3 = (s3 == 0)
z5 = (s5 == 0)

print(f"\nZeros in V3: {z3.sum()} (14.6%)")
print(f"Zeros in V5: {z5.sum()} (10.3%)")
print(f"Windows zero in both: {(z3 & z5).sum()}")
print(f"Windows zero in V3 but positive in V5: {(z3 & ~z5).sum()}")
print(f"Windows positive in V3 but zero in V5: {(~z3 & z5).sum()}")

# What are the shares for the 64 windows that were zero in V3 but positive in V5?
diff_idx = np.where(z3 & ~z5)[0]
print(f"\nMean share in V5 for the windows zero in V3: {s5[diff_idx].mean():.6f}, max={s5[diff_idx].max():.6f}")
