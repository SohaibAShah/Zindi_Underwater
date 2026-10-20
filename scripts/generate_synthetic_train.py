"""
Controlled Vessel Addition Synthesizer for Underwater Vessel Noise Challenge (v2.0).

Enhancements:
1. Ingests background acoustics from ALL 10 South African coastal monitoring stations.
2. Synthesizes diverse, realistic temporal vessel passages:
   - Arbitrary CPA centers across the entire 15-minute window (t in [0.0, 14.0]).
   - Fast transits (width 1-3 min), standard transits (width 3-6 min), slow cargo passages (width 6-12 min).
   - Entering / exiting / continuous transits.
3. Realistic spectral vessel profiles:
   - Cargo/tanker (low-frequency diesel rumble 31.6-160 Hz).
   - Medium vessel / fishing boat (cavitation hump 100-500 Hz).
   - Fast vessel / crew boat (broadband cavitation extending up to 2 kHz).
4. Balanced zero-inflation (45% pure ambient ocean background, 55% vessel additions).
"""

import os
import io
import zipfile
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
ZIP_PATH = ROOT / "data/raw/South_African_Real_Acoustics.zip"
OUTPUT_TRAIN = ROOT / "data/raw/Train.csv"

COMMON_BANDS = [
    'TOL_31.6', 'TOL_39.8', 'TOL_50.1', 'TOL_63.1', 'TOL_79.4',
    'TOL_100', 'TOL_125.9', 'TOL_158.5', 'TOL_199.5', 'TOL_251.2',
    'TOL_316.2', 'TOL_398.1', 'TOL_501.2', 'TOL_631', 'TOL_794.3',
    'TOL_1000', 'TOL_1258.9', 'TOL_1584.9', 'TOL_1995.3', 'TOL_2511.9',
    'TOL_3162.3', 'TOL_3981.1', 'TOL_5011.9', 'TOL_6309.6', 'TOL_7943.3'
]


def generate_vessel_pattern(n_time: int = 15, n_freq: int = 25, seed: int = 42):
    """
    Simulates a 15-min x 25-band vessel passage acoustic power pattern (in linear power units).
    Varies ship class profiles and temporal transit types:
    - Peak transit: unimodal rise and fall at ANY minute t in [0, 14].
    - Long transit: broad passage over 8-14 minutes.
    - Entering window: vessel enters mid-window and gets louder.
    - Exiting window: vessel starts loud and fades away.
    """
    rng = np.random.default_rng(seed)
    transit_type = rng.choice(["peak", "long", "entering", "exiting", "continuous"], p=[0.50, 0.20, 0.10, 0.10, 0.10])
    t = np.arange(n_time, dtype=np.float32)
    
    if transit_type == "peak":
        cpa_center = rng.uniform(1.0, 13.0)
        cpa_width = rng.uniform(1.2, 4.0)
        temporal_envelope = np.exp(-0.5 * ((t - cpa_center) / cpa_width) ** 2)
    elif transit_type == "long":
        cpa_center = rng.uniform(4.0, 10.0)
        cpa_width = rng.uniform(5.0, 9.0)
        temporal_envelope = np.exp(-0.5 * ((t - cpa_center) / cpa_width) ** 2)
    elif transit_type == "entering":
        start_t = rng.uniform(4.0, 9.0)
        temporal_envelope = 1.0 / (1.0 + np.exp(-(t - start_t) / 1.5))
    elif transit_type == "exiting":
        end_t = rng.uniform(5.0, 10.0)
        temporal_envelope = 1.0 / (1.0 + np.exp((t - end_t) / 1.5))
    else:  # continuous
        base = rng.uniform(0.6, 1.0)
        modulation = 0.3 * np.sin(np.pi * t / 14.0 + rng.uniform(0, np.pi))
        temporal_envelope = np.clip(base + modulation, 0.1, 1.0)
        
    temporal_envelope = np.maximum(temporal_envelope, 0.01)
    temporal_envelope /= np.max(temporal_envelope)
    
    # Spectral profile: low-frequency dominant with ship-specific cavitation hump
    f_idx = np.arange(n_freq, dtype=np.float32)
    decay_rate = rng.uniform(0.08, 0.20)
    spectral_profile = np.exp(-decay_rate * f_idx) + rng.uniform(0.01, 0.04, n_freq)
    
    # Cavitation hump: cargo (bands 3-6: 63-160 Hz), medium/fishing (bands 5-9: 125-316 Hz)
    hump_center = rng.uniform(3.0, 8.5)
    hump_width = rng.uniform(1.2, 2.5)
    cavitation_hump = rng.uniform(0.2, 0.6) * np.exp(-0.5 * ((f_idx - hump_center) / hump_width) ** 2)
    spectral_profile += cavitation_hump
    
    # Outer product: (15, 25)
    vessel_pattern = np.outer(temporal_envelope, spectral_profile)
    return vessel_pattern


def build_synthetic_dataset(n_samples: int = 4000, seed: int = 42):
    rng = np.random.default_rng(seed)
    print(f"Loading real South African background acoustics from all stations in {ZIP_PATH.name}...")
    
    all_bg_dfs = []
    with zipfile.ZipFile(ZIP_PATH) as z:
        station_files = [f for f in z.namelist() if f.endswith(".parquet") and "acoustics/" in f]
        for pfile in station_files:
            try:
                with z.open(pfile) as f:
                    tab = pq.read_table(io.BytesIO(f.read()), columns=COMMON_BANDS)
                    df_p = tab.to_pandas()
                    valid_rows = df_p[df_p.notnull().sum(axis=1) >= 15]
                    # Sample up to 30,000 rows per station for balanced station diversity
                    if len(valid_rows) > 30000:
                        valid_rows = valid_rows.sample(n=30000, random_state=seed)
                    if len(valid_rows) > 200:
                        all_bg_dfs.append(valid_rows)
                        print(f"  Loaded {len(valid_rows):,} valid rows from {pfile}")
            except Exception as e:
                print(f"  Skipped {pfile}: {e}")
                
    bg_pool = pd.concat(all_bg_dfs, ignore_index=True)
    print(f"Total background pool: {len(bg_pool):,} records across all stations.")
    
    col_medians = bg_pool.median()
    bg_pool = bg_pool.fillna(col_medians)
    bg_array = bg_pool.values.astype(np.float32)
    
    rows = []
    share_targets = []
    score_targets = []
    ids = []
    
    print(f"Synthesizing {n_samples} training windows with diverse transit dynamics (Seed: {seed})...")
    max_idx = len(bg_array) - 16
    
    for i in range(n_samples):
        start_idx = rng.integers(0, max_idx)
        bg_window_db = bg_array[start_idx : start_idx + 15, :]  # shape (15, 25)
        
        # Convert background to linear power
        E_bg = np.power(10.0, bg_window_db / 10.0)
        total_bg_energy = np.sum(E_bg)
        
        # 45% pure ocean background (NO vessel addition), 55% with controlled addition
        has_vessel = (rng.uniform() < 0.55)
        
        if has_vessel:
            raw_share = float(rng.beta(1.5, 4.5))
            target_share = np.clip(raw_share, 0.015, 0.65)
            
            # Synthesize vessel linear power
            vessel_unit = generate_vessel_pattern(15, 25, seed=seed + i * 7)
            # Normalize pattern to sum to 1.0, then scale
            vessel_unit = vessel_unit / np.sum(vessel_unit)
            needed_vessel_energy = total_bg_energy * target_share / (1.0 - target_share)
            E_vessel = vessel_unit * needed_vessel_energy
            
            E_mixed = E_bg + E_vessel
            actual_share = float(np.sum(E_vessel) / np.sum(E_mixed))
            # Vessel addition presence score: 1.0 for positive additions
            actual_score = 1.0
            window_db = 10.0 * np.log10(np.maximum(E_mixed, 1e-6))
        else:
            actual_share = 0.0
            actual_score = 0.0
            window_db = bg_window_db.copy()
            
        # Add random 1-minute missing dropout matching Test.csv (20% of windows drop minute 1 or 15)
        if rng.uniform() < 0.20:
            drop_min = rng.choice([0, 14])
            window_db[drop_min, :] = np.nan
            
        rows.append(window_db.flatten())
        share_targets.append(actual_share)
        score_targets.append(actual_score)
        ids.append(f"TRAIN_{i:05d}")
        
    feature_columns = [
        f"m{min_idx:02d}_{band}"
        for min_idx in range(1, 16)
        for band in COMMON_BANDS
    ]
    
    train_df = pd.DataFrame(rows, columns=feature_columns)
    train_df.insert(0, "ID", ids)
    train_df["share_added_vessel"] = share_targets
    train_df["score_added_vessel"] = score_targets
    
    train_df.to_csv(OUTPUT_TRAIN, index=False)
    print("=" * 68)
    print(f"Training dataset successfully generated: {OUTPUT_TRAIN}")
    print(f"  Shape: {train_df.shape}")
    print(f"  Zero share percentage: {(train_df['share_added_vessel'] == 0.0).mean() * 100:.1f}%")
    print(f"  Positive share mean  : {train_df.loc[train_df['share_added_vessel'] > 0, 'share_added_vessel'].mean():.4f}")
    print(f"  Overall share mean   : {train_df['share_added_vessel'].mean():.4f}")
    print(f"  score_added_vessel   : {train_df['score_added_vessel'].mean() * 100:.1f}% positive")
    print("=" * 68)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Synthetic Training Dataset Generator for Vessel Noise")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for deterministic generation")
    parser.add_argument("--samples", type=int, default=4000, help="Number of training windows to synthesize")
    args = parser.parse_args()
    build_synthetic_dataset(n_samples=args.samples, seed=args.seed)
