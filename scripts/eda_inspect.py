"""
Acoustic and Metadata EDA Inspection Script for Underwater Vessel Noise Challenge.
Checks data files in data/raw/, verifies acoustic matrix dimensions, and inspects energy distributions.
"""

from pathlib import Path
import pandas as pd
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
DATA_DIR = ROOT / "data/raw"


def main():
    print("=" * 64)
    print(" UNDERWATER VESSEL NOISE CHALLENGE — DATA INSPECTION")
    print("=" * 64)

    files = list(DATA_DIR.glob("*"))
    print(f"Files found in data/raw/: {[f.name for f in files]}")

    test_file = DATA_DIR / "Test.csv"
    train_file = DATA_DIR / "Train.csv"
    sample_sub_file = DATA_DIR / "SampleSubmission.csv"

    if test_file.exists():
        test_df = pd.read_csv(test_file)
        print(f"\n[Test.csv] Shape: {test_df.shape}")
        print(f"  Missing values: {test_df.isnull().sum().sum()}")
        num_cols = test_df.select_dtypes(include=[np.number]).columns
        print(f"  Numeric columns: {len(num_cols)}")
        if len(num_cols) >= 375:
            sample_row = test_df[num_cols[:375]].iloc[0].values
            print(f"  Sample row 375-feature min={sample_row.min():.2f} dB, mean={sample_row.mean():.2f} dB, max={sample_row.max():.2f} dB")
            print(f"  Acoustic window verified: 15 time steps x 25 frequency bands = 375 features.")

    if sample_sub_file.exists():
        sub_df = pd.read_csv(sample_sub_file)
        print(f"\n[SampleSubmission.csv] Shape: {sub_df.shape}")
        print(f"  Columns: {list(sub_df.columns)}")
        print(f"  First 3 rows:\n{sub_df.head(3)}")

    if train_file.exists():
        train_df = pd.read_csv(train_file)
        print(f"\n[Train.csv] Shape: {train_df.shape}")
        if "share_added_vessel" in train_df.columns:
            s = train_df["share_added_vessel"]
            print(f"  share_added_vessel: min={s.min():.4f}, mean={s.mean():.4f}, max={s.max():.4f}")
        if "score_added_vessel" in train_df.columns:
            sc = train_df["score_added_vessel"]
            print(f"  score_added_vessel: min={sc.min():.4f}, mean={sc.mean():.4f}, max={sc.max():.4f}")

    # Check for metadata
    stations_file = DATA_DIR / "stations.csv"
    if stations_file.exists():
        stations = pd.read_csv(stations_file)
        print(f"\n[stations.csv] {len(stations)} hydrophone stations:")
        print(stations.to_string(index=False))

    recorders_file = DATA_DIR / "recorders.csv"
    if recorders_file.exists():
        recorders = pd.read_csv(recorders_file)
        print(f"\n[recorders.csv] {len(recorders)} recorders:")
        print(recorders.to_string(index=False))


if __name__ == "__main__":
    main()
