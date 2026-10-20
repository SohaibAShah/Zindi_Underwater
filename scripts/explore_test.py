import pandas as pd
import numpy as np

test = pd.read_csv("data/raw/Test.csv")
acoustic_cols = [c for c in test.columns if c != "ID"]

print(f"Total test windows: {len(test)}")

# Reshape all test windows into (1500, 15, 25)
X_test = test[acoustic_cols].values.reshape(-1, 15, 25)

# Convert to linear power (P = 10^(dB/10))
# Using nanmean/nanmin/nanmax
p_test = np.power(10.0, np.clip(X_test, 20.0, 160.0) / 10.0)

# Total broadband energy per window (sum across 15 min and 25 bands)
total_energy = np.nansum(p_test, axis=(1, 2))
log_total_energy = np.log10(np.maximum(total_energy, 1e-6))

# Temporal coefficient of variation (std over mean across time)
# For each window, broadband power per minute (shape 15)
minute_power = np.nansum(p_test, axis=2) # shape (1500, 15)
min_std = np.nanstd(minute_power, axis=1)
min_mean = np.nanmean(minute_power, axis=1)
cv_temporal = min_std / (min_mean + 1e-12)

# Dynamic range across time in dB
minute_db = 10.0 * np.log10(np.maximum(minute_power, 1e-6))
dyn_range_db = np.nanmax(minute_db, axis=1) - np.nanmin(minute_db, axis=1)

print("Broadband Log10 Total Energy:")
print(pd.Series(log_total_energy).describe())

print("\nTemporal Dynamic Range (dB):")
print(pd.Series(dyn_range_db).describe())

print("\nTemporal CV (std/mean):")
print(pd.Series(cv_temporal).describe())

# Check percentile of dynamic range
print("\nPercentiles of Temporal Dynamic Range (dB):")
for p in [10, 20, 30, 40, 50, 60, 70, 80, 90]:
    print(f"  {p}th percentile: {np.percentile(dyn_range_db, p):.2f} dB")
