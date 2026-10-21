import pandas as pd

train = pd.read_csv("data/raw/Train.csv")
print("Columns with 'vessel' or 'share' or 'score':")
for c in train.columns:
    if any(k in c.lower() for k in ["vessel", "share", "score", "target"]):
        print(f"  {c}: min={train[c].min()}, mean={train[c].mean()}, max={train[c].max()}, nulls={train[c].isna().sum()}")

print("\nShape:", train.shape)
