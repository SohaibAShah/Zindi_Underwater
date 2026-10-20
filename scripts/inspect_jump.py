import pandas as pd
import numpy as np

test = pd.read_csv("data/raw/Test.csv")
acoustic_cols = [c for c in test.columns if c != "ID"]
X_test = test[acoustic_cols].values.reshape(-1, 15, 25)

# Check why dynamic range jumped to 160 dB
# Look at row 800 or rows with dynamic range > 100 dB
for i in range(1500):
    mat = X_test[i]
    min_vals = np.nanmin(mat, axis=1) # min per minute
    max_vals = np.nanmax(mat, axis=1)
    if (np.nanmax(mat) - np.nanmin(mat)) > 100:
        print(f"Row {i} (ID={test['ID'].iloc[i]}):")
        print("  NaN count in row:", np.isnan(mat).sum())
        print("  Min value in row:", np.nanmin(mat))
        print("  Max value in row:", np.nanmax(mat))
        # Print minute-by-minute broadband dB
        for m in range(15):
            print(f"    m{m+1:02d}: mean={np.nanmean(mat[m]):.1f}, min={np.nanmin(mat[m]):.1f}, max={np.nanmax(mat[m]):.1f}, nans={np.isnan(mat[m]).sum()}")
        break
