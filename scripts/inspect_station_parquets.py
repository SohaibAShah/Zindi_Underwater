import zipfile
import pyarrow.parquet as pq
import pandas as pd
import numpy as np
import io

# Let's inspect the stations in South_African_Real_Acoustics.zip
with zipfile.ZipFile("data/raw/South_African_Real_Acoustics.zip") as z:
    parquet_files = [n for n in z.namelist() if n.endswith(".parquet")]
    
    print(f"Found {len(parquet_files)} station parquet files:")
    station_stats = {}
    for pf in parquet_files:
        st_name = pf.split("/")[-1].replace(".parquet", "")
        buf = io.BytesIO(z.read(pf))
        table = pq.read_table(buf)
        df_st = table.to_pandas()
        
        tol_cols = [c for c in df_st.columns if "TOL" in c]
        means = df_st[tol_cols].mean().values
        stds = df_st[tol_cols].std().values
        station_stats[st_name] = {"means": means, "stds": stds, "rows": len(df_st), "cols": len(tol_cols)}
        print(f"  {st_name:22s} | rows: {len(df_st):8d} | mean TOL: {np.nanmean(means):6.2f} dB | std: {np.nanmean(stds):5.2f} dB")
