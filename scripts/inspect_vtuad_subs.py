import pandas as pd
import numpy as np

for name in ["sub_grand_ensemble_gbdt_nn.csv", "sub_grand_ensemble_50_50.csv", "sub_grand_ensemble_optimal_vertex.csv", "sub_vtuad_lgb_v1.csv", "sub_vtuad_lgb_v2.csv", "sub_vtuad_lgb_v3a.csv", "sub_vtuad_lgb_v3b.csv", "sub_vtuad_lgb_v3c.csv", "sub_vtuad_lgb_v3d.csv"]:
    p = f"submissions/{name}"
    df = pd.read_csv(p)
    s = df["share_added_vessel"]
    sc = df["score_added_vessel"]
    print(f"{name:38s} | share: min={s.min():.4f}, mean={s.mean():.4f}, max={s.max():.4f}, zeros={(s==0).mean()*100:4.1f}% | score: min={sc.min():.4f}, mean={sc.mean():.4f}, max={sc.max():.4f}")
