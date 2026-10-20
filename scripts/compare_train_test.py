import pandas as pd
import numpy as np

test = pd.read_csv("data/raw/Test.csv")
train = pd.read_csv("data/raw/Train.csv")

print("Test shape :", test.shape)
print("Train shape:", train.shape)

feat_cols = [c for c in test.columns if c != "ID"]
print(f"Number of acoustic features: {len(feat_cols)}")

# Compare summary stats
test_vals = test[feat_cols].values
train_vals = train[feat_cols].values

print(f"Test  - Mean: {np.nanmean(test_vals):.2f}, Std: {np.nanstd(test_vals):.2f}, Min: {np.nanmin(test_vals):.2f}, Max: {np.nanmax(test_vals):.2f}")
print(f"Train - Mean: {np.nanmean(train_vals):.2f}, Std: {np.nanstd(train_vals):.2f}, Min: {np.nanmin(train_vals):.2f}, Max: {np.nanmax(train_vals):.2f}")

# Check missing values per column
test_nans = test[feat_cols].isnull().sum()
train_nans = train[feat_cols].isnull().sum()
print(f"Test  columns with NaNs: {(test_nans > 0).sum()} (Max NaN in col: {test_nans.max()})")
print(f"Train columns with NaNs: {(train_nans > 0).sum()} (Max NaN in col: {train_nans.max()})")

# Check which bands have NaNs in Test
cols_with_nan = test_nans[test_nans > 0].index.tolist()
print(f"Sample columns with NaNs in Test: {cols_with_nan[:10]}")
