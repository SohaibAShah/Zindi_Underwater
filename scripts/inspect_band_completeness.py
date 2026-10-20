import pandas as pd
import numpy as np

test = pd.read_csv("data/raw/Test.csv")
acoustic_cols = [c for c in test.columns if c != "ID"]

# Group columns by frequency band suffix
from collections import defaultdict
band_nans = defaultdict(int)
for c in acoustic_cols:
    band_name = "_".join(c.split("_")[1:])
    band_nans[band_name] += test[c].isnull().sum()

print("NaN counts by Third-Octave band (out of 1500*15 = 22,500 total minute-cells):")
for band, count in band_nans.items():
    print(f"  {band:15s}: {count:5d} NaNs ({count/22500:.1%})")
