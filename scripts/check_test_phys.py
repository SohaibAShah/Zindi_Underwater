import sys
sys.path.insert(0, ".")
import numpy as np
import pandas as pd
from src.features import prepare_datasets

test = pd.read_csv("data/raw/Test.csv")
test_feat = prepare_datasets(test, is_test=True)

phys_share = test_feat["phys_excess_energy_share"]
print("Summary of phys_excess_energy_share on Test.csv:")
print(phys_share.describe())

print("\nQuantiles of phys_excess_energy_share on Test.csv:")
print(phys_share.quantile([0.0, 0.1, 0.2, 0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9, 1.0]))

# Check how many test rows have near-zero excess energy (< 0.05)
print(f"\nTest rows with excess energy < 0.05: {(phys_share < 0.05).sum()} / {len(phys_share)} ({(phys_share < 0.05).mean()*100:.1f}%)")
print(f"Test rows with excess energy < 0.10: {(phys_share < 0.10).sum()} / {len(phys_share)} ({(phys_share < 0.10).mean()*100:.1f}%)")
print(f"Test rows with excess energy > 0.30: {(phys_share > 0.30).sum()} / {len(phys_share)} ({(phys_share > 0.30).mean()*100:.1f}%)")
