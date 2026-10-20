import pandas as pd
import numpy as np

test = pd.read_csv("data/raw/Test.csv")
print("Total rows:", len(test))

# Check missingness by row
nan_per_row = test.isnull().sum(axis=1)
print("Rows with 0 NaNs  :", (nan_per_row == 0).sum())
print("Rows with >0 NaNs :", (nan_per_row > 0).sum())
print("Distribution of NaN counts per row:")
print(nan_per_row[nan_per_row > 0].value_counts().head(10))

# For a row with NaNs, which columns are NaN?
sample_nan_row = test[nan_per_row > 0].iloc[0]
nan_cols = sample_nan_row[sample_nan_row.isnull()].index.tolist()
print("\nSample row with NaNs:", sample_nan_row['ID'])
print("Number of NaN columns in this row:", len(nan_cols))
print("First 15 NaN columns:", nan_cols[:15])

# What about the non-NaN columns in this row?
non_nan_cols = sample_nan_row[sample_nan_row.notnull()].index.tolist()
print("First 15 non-NaN columns:", non_nan_cols[:15])
