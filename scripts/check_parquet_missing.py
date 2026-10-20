import zipfile
import io
import pyarrow.parquet as pq
import pandas as pd
import numpy as np

ZIP_PATH = "data/raw/South_African_Real_Acoustics.zip"

with zipfile.ZipFile(ZIP_PATH) as z:
    for name in z.namelist():
        if name.endswith(".parquet") and "acoustics/" in name:
            with z.open(name) as f:
                tab = pq.read_table(io.BytesIO(f.read()))
                df = tab.to_pandas()
                tol_cols = [c for c in df.columns if c.startswith("TOL_")]
                nan_rates = df[tol_cols].isnull().mean()
                missing_bands = nan_rates[nan_rates > 0.5].index.tolist()
                print(f"{name:35s}: rows={len(df):7,d}, missing bands ({len(missing_bands)}): {missing_bands[:5]}")
