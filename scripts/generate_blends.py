import sys
sys.path.insert(0, ".")
import pandas as pd
import numpy as np
from pathlib import Path
from src.utils import save_submission

ROOT = Path(".")

# Load GBDT vertex 103 zeros 32
df_gbdt = pd.read_csv("submissions/sub_vertex103_zeros32.csv")
test_ids = df_gbdt["ID"].values
gbdt_share = df_gbdt["share_added_vessel"].values
gbdt_score = df_gbdt["score_added_vessel"].values

# Load SpecNet calibrated vertex 103
df_nn = pd.read_csv("submissions/sub_nn_calibrated_vertex103.csv")
nn_share = df_nn["share_added_vessel"].values
test_prob_nn = df_nn["score_added_vessel"].values

for w_gbdt, w_nn in [(0.50, 0.50), (0.40, 0.60), (0.30, 0.70)]:
    s = w_gbdt * gbdt_share + w_nn * nn_share
    s = s * (0.1033 / np.mean(s))
    p = w_gbdt * gbdt_score + w_nn * test_prob_nn
    
    fname = f"submissions/sub_grand_ensemble_{int(w_gbdt*100)}_{int(w_nn*100)}.csv"
    save_submission(test_ids, s, p, output_path=fname)
    print(f"Generated {fname}:")
    print(f"  share: min={s.min():.5f}, mean={s.mean():.5f}, max={s.max():.5f}, zeros={(s==0).mean()*100:.1f}%")
    print(f"  score: min={p.min():.5f}, mean={p.mean():.5f}, max={p.max():.5f}")
