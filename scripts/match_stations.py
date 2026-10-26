import zipfile
import pyarrow.parquet as pq
import pandas as pd
import numpy as np
import io

# 1. Compute 25-band mean spectral profile and covariance for each station
with zipfile.ZipFile("data/raw/South_African_Real_Acoustics.zip") as z:
    parquet_files = [n for n in z.namelist() if n.endswith(".parquet")]
    
    station_profiles = {}
    for pf in parquet_files:
        st_name = pf.split("/")[-1].replace(".parquet", "")
        buf = io.BytesIO(z.read(pf))
        table = pq.read_table(buf)
        df_st = table.to_pandas()
        
        tol_cols = [c for c in df_st.columns if "TOL" in c][:25]
        mat = df_st[tol_cols].dropna().values
        mean_spec = np.mean(mat, axis=0)
        std_spec = np.std(mat, axis=0) + 1e-6
        station_profiles[st_name] = {"mean": mean_spec, "std": std_spec}

print("Station spectral profiles computed.")

# 2. Match Train.csv windows to stations
train = pd.read_csv("data/raw/Train.csv")
test = pd.read_csv("data/raw/Test.csv")

def assign_stations(df):
    tol_cols = [c for c in df.columns if "TOL" in c]
    X = df[tol_cols].values.reshape(-1, 15, 25)
    
    # Compute the 15-minute median spectrum for each window (minimizes vessel transient influence)
    med_spec = np.nanmedian(X, axis=1) # (N, 25)
    
    # Compute Mahalanobis/z-score distance to each station profile
    assigned = []
    min_dists = []
    
    st_names = list(station_profiles.keys())
    for i in range(len(med_spec)):
        s = med_spec[i]
        dists = []
        for name in st_names:
            diff = (s - station_profiles[name]["mean"]) / station_profiles[name]["std"]
            d = np.nanmean(diff ** 2)
            dists.append(d)
        best_idx = np.argmin(dists)
        assigned.append(st_names[best_idx])
        min_dists.append(dists[best_idx])
    
    return pd.Series(assigned), np.array(min_dists)

tr_stations, tr_dists = assign_stations(train)
te_stations, te_dists = assign_stations(test)

print("\n--- Train.csv Station Distribution ---")
print(tr_stations.value_counts())

print("\n--- Test.csv Station Distribution ---")
print(te_stations.value_counts())
