import sys
sys.path.insert(0, ".")
from pathlib import Path
import io
import zipfile
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]

# Check Test.csv raw string representation
with open(ROOT / "data/raw/Test.csv", "r") as f:
    header = f.readline()
    row1 = f.readline()
    row2 = f.readline()

print("Test.csv sample string representation:")
print("Row 1 (first 200 chars):", row1[:200])
print("Row 2 (first 200 chars):", row2[:200])

# Check South_African_Real_Acoustics.zip representation
with zipfile.ZipFile(ROOT / "data/raw/South_African_Real_Acoustics.zip") as z:
    for name in z.namelist()[:2]:
        if name.endswith(".parquet"):
            t = pq.read_table(io.BytesIO(z.read(name))).to_pandas()
            print(f"\n{name} TOL columns dtypes and sample:")
            print(t[['TOL_31.6', 'TOL_39.8', 'TOL_50.1']].head(3))
