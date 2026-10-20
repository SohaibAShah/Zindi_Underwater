import pandas as pd
import numpy as np

sub = pd.read_csv("submissions/sub_hurdle_ensemble_weighted.csv")
print("Submission stats:")
print(sub.describe())

print("\nQuantiles of score_added_vessel:")
print(sub["score_added_vessel"].quantile([0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]))

print("\nQuantiles of share_added_vessel:")
print(sub["share_added_vessel"].quantile([0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]))

print("\nCorrelation between share and score in submission:")
print(sub[["share_added_vessel", "score_added_vessel"]].corr())
