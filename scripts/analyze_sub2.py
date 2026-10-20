import pandas as pd
import numpy as np
import subprocess

out = subprocess.check_output(["git", "show", "d6b910f:submissions/sub_hurdle_ensemble_weighted.csv"])
import io
df_sub2 = pd.read_csv(io.BytesIO(out))

print("Submission 2 (Score: 0.761896787):")
print(df_sub2.describe())

print("\nQuantiles of share_added_vessel:")
print(df_sub2["share_added_vessel"].quantile(np.linspace(0, 1, 11)))

print("\nQuantiles of score_added_vessel:")
print(df_sub2["score_added_vessel"].quantile(np.linspace(0, 1, 11)))

# How many rows have share < 0.05 in Sub 2?
print("\nRows with share < 0.02:", (df_sub2["share_added_vessel"] < 0.02).sum())
print("Rows with share < 0.05:", (df_sub2["share_added_vessel"] < 0.05).sum())
print("Rows with share < 0.10:", (df_sub2["share_added_vessel"] < 0.10).sum())
