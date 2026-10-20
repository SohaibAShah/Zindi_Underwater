"""
Deep Learning Training Pipeline for Underwater Vessel Noise Challenge.

Trains the Multi-Modal Underwater SpecNet on NVIDIA GeForce RTX 4050 GPU:
1. Reshapes 375 acoustic features into (N, 15, 25) 2D Spectrogram matrices.
2. Extracts 86 time-invariant domain physics features.
3. 5-Fold Cross-Validation with mixed-precision GPU acceleration.
4. Vertex calibration (mean = 0.1033, 32% zeros).
5. Grand Ensembling (combining GBDT 5-fold ensemble with Deep Learning SpecNet).
"""

import os
import sys
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.preprocessing import StandardScaler

from src.utils import seed_everything, save_submission, evaluate_metrics
from src.features import prepare_datasets
from src.nn_models import train_specnet_cv

ROOT = Path(__file__).resolve().parent


def extract_spectrogram_and_tabular(df: pd.DataFrame, is_test: bool = False, scaler: StandardScaler = None):
    id_col = "ID"
    target_cols = ["share_added_vessel", "score_added_vessel"]
    
    # 1. 2D Spectrogram extraction: (N, 15, 25)
    acoustic_cols = [c for c in df.columns if c != id_col and c not in target_cols and (c.startswith("m") and "_TOL_" in c)]
    raw_vals = df[acoustic_cols].values.reshape(-1, 15, 25).astype(np.float32)
    
    # Impute NaNs along time axis with band median, then 60.0 dB safe floor
    for i in range(len(raw_vals)):
        mat = raw_vals[i]
        if np.isnan(mat).any():
            meds = np.nanmedian(mat, axis=0)
            overall_med = np.nanmedian(mat) if not np.all(np.isnan(mat)) else 60.0
            meds = np.where(np.isnan(meds), overall_med, meds)
            for c in range(25):
                nan_r = np.isnan(mat[:, c])
                mat[nan_r, c] = meds[c]
            raw_vals[i] = mat
            
    # Normalize spectrogram dB values to roughly [-2.0, 2.0]
    spec_norm = (raw_vals - 80.0) / 20.0
    
    # 2. Extract 86 domain physics features
    feat_df = prepare_datasets(df, is_test=is_test)
    domain_cols = [c for c in feat_df.columns if c not in [id_col] + target_cols and not (c.startswith("m") and "_TOL_" in c)]
    tab_vals = feat_df[domain_cols].values.astype(np.float32)
    
    if scaler is None:
        scaler = StandardScaler()
        tab_norm = scaler.fit_transform(tab_vals)
    else:
        tab_norm = scaler.transform(tab_vals)
        
    return spec_norm, tab_norm, scaler


def main():
    parser = argparse.ArgumentParser(description="Underwater Vessel Noise Deep Learning Pipeline")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for strict leaderboard reproducibility")
    parser.add_argument("--epochs", type=int, default=30, help="Number of training epochs per fold")
    parser.add_argument("--batch-size", type=int, default=64, help="Batch size for DataLoader")
    parser.add_argument("--lr", type=float, default=1e-3, help="Learning rate for AdamW")
    args = parser.parse_args()
    seed = args.seed

    seed_everything(seed)
    os.makedirs(ROOT / "models", exist_ok=True)
    os.makedirs(ROOT / "submissions", exist_ok=True)
    os.makedirs(ROOT / "oof", exist_ok=True)

    print("=" * 80, flush=True)
    print("  ZINDI UNDERWATER VESSEL NOISE CHALLENGE — DEEP LEARNING MULTI-MODAL PIPELINE", flush=True)
    print("  Architecture: 2D Spectrogram CNN + Temporal Bi-GRU + Tabular MLP Fusion", flush=True)
    print(f"  5-Fold Stratified Cross-Validation on NVIDIA RTX 4050 GPU (Seed: {seed})", flush=True)
    print("=" * 80, flush=True)

    train_path = ROOT / "data/raw/Train.csv"
    test_path = ROOT / "data/raw/Test.csv"

    print("\n[1/5] Loading Datasets from data/raw/...", flush=True)
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)

    y_share = train["share_added_vessel"].values.astype(np.float32)
    y_binary = ((train["score_added_vessel"] > 0.5) | (train["share_added_vessel"] > 0.001)).values.astype(np.float32)
    test_ids = test["ID"].copy()

    print(f"  Train samples: {len(train):,}, Test samples: {len(test):,}", flush=True)
    print(f"  Zero share background windows: {(y_share == 0.0).mean() * 100:.1f}%", flush=True)

    print("\n[2/5] Preparing Multi-Modal Inputs (2D Spectrograms + Domain Features)...", flush=True)
    spec_train, tab_train, scaler = extract_spectrogram_and_tabular(train, is_test=False)
    spec_test, tab_test, _ = extract_spectrogram_and_tabular(test, is_test=True, scaler=scaler)

    print(f"  Spectrogram Tensor Shape: {spec_train.shape} (Time x Frequency)", flush=True)
    print(f"  Tabular Physics Features Shape: {tab_train.shape}", flush=True)

    # -------------------------------------------------------------
    # 5-Fold Training with SpecNet
    # -------------------------------------------------------------
    print(f"\n[3/5] Training 5-Fold Underwater SpecNet (Epochs: {args.epochs}, Batch: {args.batch_size})...", flush=True)
    oof_share_nn, test_share_nn, oof_prob_nn, test_prob_nn, nn_metrics = train_specnet_cv(
        spec_train, tab_train, y_share, y_binary,
        spec_test, tab_test,
        n_splits=5, epochs=args.epochs, batch_size=args.batch_size, lr=args.lr, seed=seed
    )

    # Cache OOF and Test predictions
    np.save(ROOT / "oof/oof_share_nn.npy", oof_share_nn)
    np.save(ROOT / "oof/test_share_nn.npy", test_share_nn)
    np.save(ROOT / "oof/oof_prob_nn.npy", oof_prob_nn)
    np.save(ROOT / "oof/test_prob_nn.npy", test_prob_nn)

    # Save raw neural net predictions
    save_submission(
        test_ids, test_share_nn, test_prob_nn,
        output_path=str(ROOT / "submissions/sub_nn_raw.csv")
    )

    # -------------------------------------------------------------
    # Post-Processing: Vertex Calibration for Deep Learning Model
    # -------------------------------------------------------------
    print("\n[4/5] Applying Analytical Vertex Calibration (Mean = 0.1033, 32% zeros)...", flush=True)
    thresh_32 = np.percentile(test_prob_nn, 32)
    nn_gated = np.where(test_prob_nn > thresh_32, test_share_nn, 0.0)
    nn_calibrated = nn_gated * (0.1033 / (np.mean(nn_gated) + 1e-12))

    save_submission(
        test_ids, nn_calibrated, test_prob_nn,
        output_path=str(ROOT / "submissions/sub_nn_calibrated_vertex103.csv")
    )

    # -------------------------------------------------------------
    # Grand Ensemble: GBDT 5-Fold Ensemble + Deep Learning SpecNet
    # -------------------------------------------------------------
    print("\n[5/5] Building Grand Multi-Modal Ensemble (GBDT + Deep Learning SpecNet)...", flush=True)
    gbdt_sub_path = ROOT / "submissions/sub_vertex103_zeros32.csv"
    if gbdt_sub_path.exists():
        df_gbdt = pd.read_csv(gbdt_sub_path)
        gbdt_share = df_gbdt["share_added_vessel"].values
        gbdt_score = df_gbdt["score_added_vessel"].values

        # Blend: 70% GBDT + 30% Deep Learning SpecNet
        grand_share = 0.70 * gbdt_share + 0.30 * nn_calibrated
        grand_share = grand_share * (0.1033 / np.mean(grand_share))
        grand_score = 0.70 * gbdt_score + 0.30 * test_prob_nn

        save_submission(
            test_ids, grand_share, grand_score,
            output_path=str(ROOT / "submissions/sub_grand_ensemble_gbdt_nn.csv")
        )
        print("  Grand Ensemble created: submissions/sub_grand_ensemble_gbdt_nn.csv", flush=True)

    print("\n" + "=" * 80, flush=True)
    print("  DEEP LEARNING PIPELINE EXECUTION COMPLETE!", flush=True)
    print(f"  SpecNet 5-Fold OOF Score (1-RMSE): {nn_metrics['leaderboard_score']:.5f} (RMSE: {nn_metrics['rmse']:.5f})", flush=True)
    print(f"  SpecNet Detection ROC-AUC: {nn_metrics['auc']:.5f}", flush=True)
    print("=" * 80, flush=True)


if __name__ == "__main__":
    main()
