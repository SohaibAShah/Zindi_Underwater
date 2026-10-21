import pandas as pd
from pathlib import Path

sub_dir = Path("submissions")
for p in sorted(sub_dir.glob("*.csv")):
    if "sample" in p.name.lower():
        continue
    df = pd.read_csv(p)
    print(f"{p.name:35s} | share: min={df['share_added_vessel'].min():.4f}, mean={df['share_added_vessel'].mean():.4f}, max={df['share_added_vessel'].max():.4f}, zeros={(df['share_added_vessel']==0).mean()*100:4.1f}% | score: min={df['score_added_vessel'].min():.4f}, mean={df['score_added_vessel'].mean():.4f}, max={df['score_added_vessel'].max():.4f}")
