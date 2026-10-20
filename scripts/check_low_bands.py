import zipfile
import io
import pyarrow.parquet as pq
import pandas as pd

ZIP_PATH = "data/raw/South_African_Real_Acoustics.zip"

with zipfile.ZipFile(ZIP_PATH) as z:
    for name in z.namelist():
        if name.endswith(".parquet") and "acoustics/" in name:
            with z.open(name) as f:
                tab = pq.read_table(io.BytesIO(f.read()))
                df = tab.to_pandas()
                low_cols = [c for c in ['TOL_31.6', 'TOL_39.8', 'TOL_50.1', 'TOL_63.1', 'TOL_79.4', 'TOL_100'] if c in df.columns]
                nan_rate = df[low_cols].isnull().mean().mean() if low_cols else 1.0
                print(f"{name:35s}: low band missing rate = {nan_rate:.2%}")
