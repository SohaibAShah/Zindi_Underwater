import sys
sys.path.insert(0, ".")
from pathlib import Path
import io
import zipfile
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
with zipfile.ZipFile(ROOT / "data/raw/South_African_Real_Acoustics.zip") as z:
    for name in z.namelist()[:3]:
        if name.endswith(".parquet"):
            t = pq.read_table(io.BytesIO(z.read(name))).to_pandas()
            print(f"{name} TOL_31.6 values:")
            print(t['TOL_31.6'].dropna().head(5).tolist())
