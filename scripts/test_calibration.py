import numpy as np
import pandas as pd

# Load our submissions
sub2 = pd.read_csv("submissions/sub_hurdle_ensemble_weighted.csv")
print("Current sub_hurdle_ensemble_weighted:")
print(sub2.describe())

share = sub2["share_added_vessel"].values
score = sub2["score_added_vessel"].values

# Test various thresholding and calibration strategies:
# Strategy 1: Gated by score quantile
# If score is in bottom 40% or 50%, set share to 0.0
for q in [0.30, 0.40, 0.45, 0.50]:
    threshold = np.quantile(score, q)
    gated_share = np.where(score >= threshold, share, 0.0)
    print(f"\nGating at {q*100:.0f}th percentile (thresh={threshold:.4f}):")
    print(f"  Zeros: {(gated_share == 0).mean()*100:.1f}%")
    print(f"  Mean : {np.mean(gated_share):.4f}")
    print(f"  Positive Mean: {np.mean(gated_share[gated_share > 0]):.4f}")

# Strategy 2: Scale calibration
# If the target mean is ~ 0.10:
# Scale positive shares so overall mean is 0.09 - 0.10
for target_mean in [0.08, 0.10, 0.12]:
    threshold = np.quantile(score, 0.45)
    gated = np.where(score >= threshold, share, 0.0)
    current_mean = np.mean(gated)
    scaled = gated * (target_mean / current_mean)
    print(f"\nTarget Mean {target_mean:.2f} (with 45% zeros):")
    print(f"  Zeros: {(scaled == 0).mean()*100:.1f}%")
    print(f"  Overall Mean: {np.mean(scaled):.4f}")
    print(f"  Positive Mean: {np.mean(scaled[scaled > 0]):.4f}")
    print(f"  Max: {np.max(scaled):.4f}")
