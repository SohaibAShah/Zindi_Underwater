import numpy as np
import pandas as pd
from scipy.stats import spearmanr, pearsonr

df_gbdt = pd.read_csv("submissions/sub_vertex103_zeros32.csv")
df_nn = pd.read_csv("submissions/sub_nn_calibrated_vertex103.csv")
df_grand = pd.read_csv("submissions/sub_grand_ensemble_gbdt_nn.csv")

s_gbdt = df_gbdt["share_added_vessel"].values
s_nn = df_nn["share_added_vessel"].values
s_grand = df_grand["share_added_vessel"].values

p_gbdt = df_gbdt["score_added_vessel"].values
p_nn = df_nn["score_added_vessel"].values
p_grand = df_grand["score_added_vessel"].values

print("Pearson corr (share):", pearsonr(s_gbdt, s_nn)[0])
print("Spearman corr (share):", spearmanr(s_gbdt, s_nn)[0])
print("Pearson corr (prob):", pearsonr(p_gbdt, p_nn)[0])
print("Spearman corr (prob):", spearmanr(p_gbdt, p_nn)[0])

print("\nZero percentages:")
print("GBDT zeros %:", np.mean(s_gbdt == 0.0) * 100)
print("SpecNet zeros %:", np.mean(s_nn == 0.0) * 100)
print("Grand zeros %:", np.mean(s_grand == 0.0) * 100)

print("\nMean presence probabilities:")
print("GBDT prob mean:", np.mean(p_gbdt))
print("SpecNet prob mean:", np.mean(p_nn))
print("Grand prob mean:", np.mean(p_grand))
