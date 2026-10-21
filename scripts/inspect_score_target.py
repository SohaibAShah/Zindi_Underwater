import pandas as pd
import numpy as np

train = pd.read_csv("data/raw/Train.csv")
s = train["score_added_vessel"]
print("score_added_vessel unique values count:", s.nunique())
print("Value counts:\n", s.value_counts().head(15))
print("Quantiles:\n", s.quantile([0.0, 0.1, 0.25, 0.5, 0.75, 0.9, 1.0]))

print("\nRelationship between share_added_vessel and score_added_vessel:")
print("When share == 0, score values:\n", train[train["share_added_vessel"] == 0]["score_added_vessel"].value_counts())
print("When share > 0, score values:\n", train[train["share_added_vessel"] > 0]["score_added_vessel"].describe())
