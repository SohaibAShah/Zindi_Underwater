"""
Controlled Vessel Addition Synthesizer for Underwater Vessel Noise Challenge.

Methodology:
1. Extracts real 15-minute ambient background acoustic windows from South African hydrophone records across multiple coastal stations.
2. Synthesizes vessel passages using physical underwater acoustics:
   - Balanced zero-inflation: ~45% pure ambient ocean background (no addition, target=0.0).
   - ~55% with controlled vessel passage additions (target > 0.0).
   - Temporal CPA (Closest Point of Approach) envelope: Gaussian / Lorentzian pulse peaking near center.
   - Spectral Profile: Low-frequency dominated power spectrum (blade cavitation + diesel machinery: 31.6 Hz - 500 Hz).
3. Adds acoustic power linearly: E_mixed = E_bg + E_vessel.
4. Computes exact ground-truth share_added_vessel = sum(E_vessel) / sum(E_mixed).
5. Exports formatted data/raw/Train.csv matching Test.csv schema.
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
    'TOL_31.6', 'TOL_39.8', 'TOL_50.1', 'TOL_63.1', 'TOL_79.4', 'TOL_100',
    'TOL_125.9', 'TOL_158.5', 'TOL_199.5', 'TOL_251.2', 'TOL_316.2', 'TOL_398.1',
    'TOL_501.2', 'TOL_631', 'TOL_794.3', 'TOL_1000', 'TOL_1258.9', 'TOL_1584.9',
    'TOL_1995.3', 'TOL_2511.9', 'TOL_3162.3', 'TOL_3981.1', 'TOL_5011.9',
    'TOL_6309.6', 'TOL_7943.3'
]


def generate_vessel_pattern(n_time: int = 15, n_freq: int = 25, seed: int = 42):
    """
    Simulates a 15-min x 25-band vessel passage acoustic power pattern (in linear power units).
    Varies ship class profiles (cargo, tanker, fishing boat, tugboat).
    """
    rng = np.random.default_rng(seed)
    
    # 1. Temporal CPA pulse (Closest Point of Approach)
    # Vessel passage peaks mostly between minute 3 and minute 11
    cpa_center = rng.uniform(3.5, 10.5)
    cpa_width = rng.uniform(1.8, 4.2)
    t = np.arange(n_time, dtype=np.float32)
    # Bell-shaped temporal modulation
    temporal_envelope = np.exp(-0.5 * ((t - cpa_center) / cpa_width) ** 2)
    
    # 2. Spectral profile (heavy in low frequencies, dropping exponentially with frequency)
    f_idx = np.arange(n_freq, dtype=np.float32)
    # Vary spectral decay rate depending on ship type (e.g. slow speed cargo vs faster vessels)
    decay_rate = rng.uniform(0.12, 0.22)
    spectral_profile = np.exp(-decay_rate * f_idx) + rng.uniform(0.01, 0.05, n_freq)
    
    # Add blade cavitation hump around bands 4-8 (79.4 Hz - 199.5 Hz)
    hump_center = rng.uniform(4.0, 7.5)
    cavitation_hump = 0.4 * np.exp(-0.5 * ((f_idx - hump_center) / 1.5) ** 2)
    spectral_profile += cavitation_hump
    
    # 2D vessel energy: outer product (15, 25)
    vessel_pattern = np.outer(temporal_envelope, spectral_profile)
    # Normalize to unit energy
    vessel_pattern /= (np.sum(vessel_pattern) + 1e-12)
    return vessel_pattern


def build_synthetic_dataset(n_samples: int = 3500, seed: int = 42):
    rng = np.random.default_rng(seed)
    print(f"Loading real South African background acoustics from {ZIP_PATH.name}...")
    
    with zipfile.ZipFile(ZIP_PATH) as z:
        target_parquet_files = [
            'acoustics/09_Fish_Hoek.parquet',
            'acoustics/04_Bird_Island.parquet',
            'acoustics/02_Durban.parquet',
            'acoustics/03_Cape_Recife.parquet',
            'acoustics/10_Sea_Point.parquet'
        ]
        
        all_bg_dfs = []
        for pfile in target_parquet_files:
            try:
                with z.open(pfile) as f:
                    tab = pq.read_table(io.BytesIO(f.read()), columns=COMMON_BANDS)
                    df_p = tab.to_pandas()
                    valid_rows = df_p[df_p.notnull().sum(axis=1) >= 15]
                    if len(valid_rows) > 300:
                        all_bg_dfs.append(valid_rows)
                        print(f"  Loaded {len(valid_rows):,} valid rows from {pfile}")
            except Exception as e:
                print(f"  Warning loading {pfile}: {e}")
                
    bg_pool = pd.concat(all_bg_dfs, ignore_index=True)
    print(f"Total background pool: {len(bg_pool):,} records across stations.")
    
    col_medians = bg_pool.median()
    bg_pool = bg_pool.fillna(col_medians)
    bg_array = bg_pool.values.astype(np.float32)
    
    rows_list = []
    share_targets = []
    score_targets = []
    ids = []
    
    print(f"Synthesizing {n_samples} training windows with balanced zero-inflation (Seed: {seed})...")
    max_idx = len(bg_array) - 16
    
    for i in range(n_samples):
        # Sample consecutive 15 minutes of real ocean background
        start_idx = rng.integers(0, max_idx)
        bg_window_db = bg_array[start_idx : start_idx + 15, :]  # shape (15, 25)
        
        # Convert dB to linear energy: E = 10^(dB / 10)
        E_bg = np.power(10.0, bg_window_db / 10.0)
        total_bg_energy = np.sum(E_bg)
        
        # 45% pure ocean background (NO vessel addition), 55% with controlled addition
        has_vessel = (rng.uniform() < 0.55)
        
        if has_vessel:
            # Energy share distribution: Beta(1.5, 5.0), realistic maritime traffic share [0.01, 0.55]
            raw_share = float(rng.beta(1.5, 5.0))
            target_share = np.clip(raw_share, 0.015, 0.65)
            
            # Synthesize vessel linear power
            vessel_unit = generate_vessel_pattern(15, 25, seed=seed + i)
            # share = E_vessel / (E_bg + E_vessel) => E_vessel = E_bg * share / (1 - share)
            needed_vessel_energy = total_bg_energy * target_share / (1.0 - target_share)
            E_vessel = vessel_unit * needed_vessel_energy
            
            E_mixed = E_bg + E_vessel
            actual_share = float(np.sum(E_vessel) / np.sum(E_mixed))
            actual_score = 1.0
        else:
            E_mixed = E_bg
            actual_share = 0.0
            actual_score = 0.0
            
        # Convert mixed linear energy back to dB
        mixed_db = 10.0 * np.log10(np.maximum(E_mixed, 1e-6))
        
        # Flatten into 375 features
        flat_features = mixed_db.reshape(-1)
        
        rows_list.append(flat_features)
        share_targets.append(actual_share)
        score_targets.append(actual_score)
        ids.append(f"TRAIN_{i:05d}")
        
    feature_columns = [
        f"m{min_idx:02d}_{band}"
        for min_idx in range(1, 16)
        for band in COMMON_BANDS
    ]
    
    train_df = pd.DataFrame(rows_list, columns=feature_columns)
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
    parser.add_argument("--samples", type=int, default=3500, help="Number of training windows to synthesize")
    args = parser.parse_args()
    build_synthetic_dataset(n_samples=args.samples, seed=args.seed)
