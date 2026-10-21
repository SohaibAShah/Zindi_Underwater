import pandas as pd
import numpy as np

train = pd.read_csv("data/raw/Train.csv")
test = pd.read_csv("data/raw/Test.csv")

print("Train ID sample:", train["ID"].head().tolist())
print("Test ID sample:", test["ID"].head().tolist())

# Let's inspect the ID strings - are they random hashes or is there metadata?
print("Train ID lengths:", train["ID"].apply(len).unique())
print("Test ID lengths:", test["ID"].apply(len).unique())

# What columns exist besides TOL?
non_tol_tr = [c for c in train.columns if "TOL" not in c]
non_tol_te = [c for c in test.columns if "TOL" not in c]
print("Non-TOL train columns:", non_tol_tr)
print("Non-TOL test columns:", non_tol_te)
