import sys
sys.path.insert(0, ".")
from pathlib import Path
import numpy as np
import pandas as pd
from scipy.signal import find_peaks

ROOT = Path(__file__).resolve().parents[1]

test_df = pd.read_csv(ROOT / "data/raw/Test.csv")
data_cols = [c for c in test_df.columns if c != "ID"]
X = test_df[data_cols].to_numpy(dtype=np.float64).reshape(-1, 15, 25)
N = len(test_df)

E = 10.0 ** (X / 10.0)
present = np.isfinite(X).all(axis=2)
tot_E = np.nansum(E, axis=(1, 2))

# Total broadband energy per minute (N, 15)
min_E = np.nansum(E, axis=2)

# Propulsion band energy per minute (bands 2-16)
prop_E = np.nansum(E[:, :, 2:17], axis=2)

# High-frequency band energy per minute (bands 20-24)
high_E = np.nansum(E[:, :, 20:25], axis=2)

# For each window, analyze the temporal shape:
# A vessel CPA transit has a single prominent convex hump in time (rise then fall).
# Compute convexity, peak-to-base ratio, and width.
results = []
for i in range(N):
    p_profile = prop_E[i]
    pres = present[i]
    if pres.sum() < 8:
        results.append({"id": test_df["ID"].iloc[i], "has_hump": False, "snr": 0, "width": 0})
        continue
    
    y = p_profile[pres]
    y_db = 10.0 * np.log10(y + 1e-12)
    
    # Baseline floor
    floor_db = np.percentile(y_db, 20)
    peak_db = np.max(y_db)
    snr_db = peak_db - floor_db
    
    # Find peaks in the 15-minute envelope
    peaks, props = find_peaks(y_db, prominence=3.0, width=1.0)
    has_single_transit = (len(peaks) == 1) and (snr_db >= 5.0)
    
    results.append({
        "id": test_df["ID"].iloc[i],
        "snr_db": snr_db,
        "n_peaks": len(peaks),
        "has_transit": has_single_transit,
        "peak_idx": np.argmax(y_db),
        "tot_E": tot_E[i]
    })

res_df = pd.DataFrame(results)
print("--- Test Set Transit Analysis (1,500 windows) ---")
print(f"Windows with Prominent Single Peak (SNR >= 5 dB): {res_df['has_transit'].sum()} ({res_df['has_transit'].mean()*100:.1f}%)")
print(f"Windows with SNR >= 10 dB: {(res_df['snr_db'] >= 10).sum()} ({(res_df['snr_db'] >= 10).mean()*100:.1f}%)")
print(f"Windows with SNR >= 6 dB : {(res_df['snr_db'] >= 6).sum()} ({(res_df['snr_db'] >= 6).mean()*100:.1f}%)")
print(f"Windows with SNR < 4 dB  : {(res_df['snr_db'] < 4).sum()} ({(res_df['snr_db'] < 4).mean()*100:.1f}%)")

print("\nSNR distribution percentiles (dB):")
for p in [10, 25, 50, 75, 85, 90, 95]:
    print(f"  p{p:02d}: {np.percentile(res_df['snr_db'], p):.2f} dB")
