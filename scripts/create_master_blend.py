import sys
sys.path.insert(0, ".")
import pandas as pd
import numpy as np
from scipy.stats import pearsonr, spearmanr
from src.utils import save_submission

df_super = pd.read_csv("submissions/sub_super_ensemble_specnet_invlgb_vertex103.csv")
df_vtuad = pd.read_csv("submissions/sub_vtuad_station_calib_vertex103.csv")

s_sup = df_super["share_added_vessel"].values
s_vtu = df_vtuad["share_added_vessel"].values
p_sup = df_super["score_added_vessel"].values
p_vtu = df_vtuad["score_added_vessel"].values

print("Pearson corr (share):", pearsonr(s_sup, s_vtu)[0])
print("Spearman corr (share):", spearmanr(s_sup, s_vtu)[0])
print("Pearson corr (score):", pearsonr(p_sup, p_vtu)[0])
print("Spearman corr (score):", spearmanr(p_sup, p_vtu)[0])

# Grand Master Blend: 70% Super-Ensemble + 30% VTUAD Station Calibrated
master_share = 0.70 * s_sup + 0.30 * s_vtu
master_share = master_share * (0.1033 / np.mean(master_share))
master_prob = 0.70 * p_sup + 0.30 * p_vtu

output_path = "submissions/sub_master_ensemble_specnet_vtuad_vertex103.csv"
save_submission(df_super["ID"].values, master_share, master_prob, output_path=output_path)
print(f"\nGenerated {output_path}:")
print(f"  share: min={master_share.min():.5f}, mean={master_share.mean():.5f}, max={master_share.max():.5f}, zeros={(master_share==0).mean()*100:.1f}%")
print(f"  score: min={master_prob.min():.5f}, mean={master_prob.mean():.5f}, max={master_prob.max():.5f}")
