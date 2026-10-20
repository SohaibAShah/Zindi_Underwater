import zipfile
import io
import pyarrow.parquet as pq
import pandas as pd
import numpy as np

stations_df = pd.read_csv("data/raw/stations.csv")
print("Stations:")
print(stations_df[['station_id', 'site', 'instrument']])

recorders_df = pd.read_csv("data/raw/recorders.csv")
print("\nRecorders:")
print(recorders_df)
