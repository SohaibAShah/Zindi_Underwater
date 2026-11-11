import sys
sys.path.insert(0, ".")
from pathlib import Path
import io
import zipfile
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]

print("Loading Test.csv...")
test_df = pd.read_csv(ROOT / "data/raw/Test.csv")
data_cols = [c for c in test_df.columns if c != "ID"]
X_test = test_df[data_cols].to_numpy(dtype=np.float32).reshape(-1, 15, 25)

BANDS = ['TOL_31.6', 'TOL_39.8', 'TOL_50.1', 'TOL_63.1', 'TOL_79.4', 'TOL_100', 'TOL_125.9', 'TOL_158.5',
         'TOL_199.5', 'TOL_251.2', 'TOL_316.2', 'TOL_398.1', 'TOL_501.2', 'TOL_631', 'TOL_794.3', 'TOL_1000',
         'TOL_1258.9', 'TOL_1584.9', 'TOL_1995.3', 'TOL_2511.9', 'TOL_3162.3', 'TOL_3981.1', 'TOL_5011.9',
         'TOL_6309.6', 'TOL_7943.3']

print("Checking first minute of test windows against South_African_Real_Acoustics.zip...")
tst_m0 = X_test[:, 0, :] # (1500, 25)
finite_m0 = np.isfinite(tst_m0).all(axis=1)

with zipfile.ZipFile(ROOT / "data/raw/South_African_Real_Acoustics.zip") as z:
    for f in sorted(n for n in z.namelist() if n.endswith(".parquet")):
        df = pq.read_table(io.BytesIO(z.read(f)), columns=BANDS).to_pandas().to_numpy(np.float32)
        print(f"Station file {f}: {len(df)} rows")
        
        # Check if any row in df exactly matches any row in tst_m0
        # If test windows have NO vessel added, test == background!
        diff = np.abs(df[:, None, :5] - tst_m0[None, :100, :5]) # compare first 5 bands on 100 test windows
        close = (diff < 1e-4).all(axis=2)
        if close.any():
            matches = np.argwhere(close)
            print(f"  FOUND EXACT MATCH in {f}! Matches: {len(matches)}")
            print(f"  Example: df row {matches[0][0]} matches test window {matches[0][1]}")
