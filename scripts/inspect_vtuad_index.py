import pandas as pd
import numpy as np

idx = pd.read_csv("data/processed/vtuad_tol/index.csv")
print("VTUAD Index summary:")
print(f"Total entries: {len(idx)}")
print("Labels distribution:")
print(idx["label"].value_counts())
print("\nHulls count:", idx["hull_id"].nunique())
print("Duration (seconds):", idx["seconds"].describe())
