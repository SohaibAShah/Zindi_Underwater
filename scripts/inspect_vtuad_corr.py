import pandas as pd
import numpy as np
from scipy.stats import pearsonr, spearmanr

df_grand = pd.read_csv("submissions/sub_grand_ensemble_optimal_vertex.csv")
df_vtuad = pd.read_csv("submissions/sub_vtuad_lgb_v3d.csv")

s_grand = df_grand["share_added_vessel"].values
s_vtuad = df_vtuad["share_added_vessel"].values
p_grand = df_grand["score_added_vessel"].values
p_vtuad = df_vtuad["score_added_vessel"].values

print("Pearson corr (share):", pearsonr(s_grand, s_vtuad)[0])
print("Spearman corr (share):", spearmanr(s_grand, s_vtuad)[0])
print("Pearson corr (score):", pearsonr(p_grand, p_vtuad)[0])
print("Spearman corr (score):", spearmanr(p_grand, p_vtuad)[0])

# What does vtuad predict on the lowest-energy windows?
# Let's inspect test set total energy vs vtuad predictions
test = pd.read_csv("data/raw/Test.csv")
cols = [c for c in test.columns if c != "ID"]
X = test[cols].values.reshape(-1, 15, 25)
E = 10 ** (np.clip(X, 20, 160) / 10)
tot_E = np.nansum(E, axis=(1, 2))

print("\nCorrelation with raw total energy:")
print("  Grand ensemble share vs tot_E:", spearmanr(s_grand, tot_E)[0])
print("  VTUAD share vs tot_E         :", spearmanr(s_vtuad, tot_E)[0])
