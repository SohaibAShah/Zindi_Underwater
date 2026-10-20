import os
import sys
import argparse
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
from sklearn.linear_model import Ridge
from scipy.optimize import minimize

from src.utils import seed_everything, save_submission, evaluate_metrics
from src.features import prepare_datasets
from src.models import (
    train_hurdle_lgb_cv,
    train_hurdle_catboost_cv,
    train_hurdle_xgb_cv,
    train_lgb_cv
)

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description="Underwater Vessel Noise Challenge Master Pipeline")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for strict leaderboard reproducibility")
    parser.add_argument("--feature-mode", choices=["domain_only", "all"], default="domain_only", help="Feature set: time-invariant domain physics only or all features")
    parser.add_argument("--skip-cb", action="store_true", help="Skip CatBoost for rapid debugging")
    parser.add_argument("--skip-xgb", action="store_true", help="Skip XGBoost for rapid debugging")
    args = parser.parse_args()
    seed = args.seed

    seed_everything(seed)
    os.makedirs(ROOT / "models", exist_ok=True)
    os.makedirs(ROOT / "submissions", exist_ok=True)
    os.makedirs(ROOT / "oof", exist_ok=True)

    print("=" * 78, flush=True)
    print("  ZINDI UNDERWATER VESSEL NOISE CHALLENGE (FRENCH EMBASSY IN SOUTH AFRICA)", flush=True)
    print("  Two-Stage Hurdle Architecture (Detection Classifier + Conditional Regressor)", flush=True)
    print("  Primary Leaderboard Metric: 1.0 - RMSE(share_added_vessel)", flush=True)
    print("  Diagnostic Metric: ROC-AUC(score_added_vessel)", flush=True)
    print(f"  5-Fold Stratified Cross-Validation & Multi-GBDT Ensembling (Random Seed: {seed})", flush=True)
    print("=" * 78, flush=True)

    train_path = ROOT / "data/raw/Train.csv"
    test_path = ROOT / "data/raw/Test.csv"

    if not train_path.exists() or not test_path.exists():
        raise FileNotFoundError(
            f"Required dataset files not found! Train: {train_path.exists()}, Test: {test_path.exists()}\n"
            f"Please ensure data/raw/Test.csv and data/raw/Train.csv are in place."
        )

    print("\n[1/6] Loading Datasets from data/raw/...", flush=True)
    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)

    target_share = "share_added_vessel"
    target_score = "score_added_vessel"
    id_col = "ID"

    y_share = train[target_share].copy()
    
    # Binary detection ground truth (1 if vessel addition is present, 0 if pure ambient background)
    if target_score in train.columns:
        y_binary = ((train[target_score] > 0.5) | (y_share > 0.001)).astype(int)
    else:
        y_binary = (y_share > 0.001).astype(int)
        
    test_ids = test[id_col].copy()

    print(f"  Train Shape : {train.shape}", flush=True)
    print(f"  Test Shape  : {test.shape}", flush=True)
    print(f"  Zero share background windows: {(y_share == 0.0).mean() * 100:.1f}%", flush=True)
    print(f"  Positive vessel windows       : {(y_share > 0.0).mean() * 100:.1f}%", flush=True)
    print(f"  Mean positive share           : {y_share[y_share > 0].mean():.4f}", flush=True)
    print(f"  Overall mean share            : {y_share.mean():.4f}", flush=True)

    # -------------------------------------------------------------
    # Feature Engineering
    # -------------------------------------------------------------
    print("\n[2/6] Extracting Acoustic Physics & CPA Domain Features...", flush=True)
    train_feat = prepare_datasets(train)
    test_feat = prepare_datasets(test, is_test=True)

    drop_cols = [id_col, target_share, target_score]
    if args.feature_mode == "domain_only":
        # Time-invariant domain acoustic physics features (86 features, preventing minute-specific overfitting)
        feature_cols = [c for c in train_feat.columns if c not in drop_cols and not (c.startswith("m") and "_TOL_" in c)]
        print(f"  Feature Mode: Time-Invariant Domain Physics (86 features)", flush=True)
    else:
        feature_cols = [c for c in train_feat.columns if c not in drop_cols]
        print(f"  Feature Mode: All Features (Domain + Raw Acoustic Spectrogram, {len(feature_cols)} features)", flush=True)

    X = train_feat[feature_cols].copy()
    X_test = test_feat[feature_cols].copy()

    print(f"  Engineered Feature Space: {X.shape[1]} features (from {len(feature_cols)} inputs)", flush=True)

    # -------------------------------------------------------------
    # Step 1: Baseline Single-Stage Ridge Regressor (5-Fold CV)
    # -------------------------------------------------------------
    print(f"\n[3/6] Running Baseline Ridge (5-Fold CV, Seed: {seed})...", flush=True)
    kf = KFold(n_splits=5, shuffle=True, random_state=seed)
    oof_baseline = np.zeros(len(X))
    test_baseline = np.zeros(len(X_test))

    for fold, (tr_idx, va_idx) in enumerate(kf.split(X, y_share)):
        X_tr, y_tr = X.iloc[tr_idx], y_share.iloc[tr_idx]
        X_va, y_va = X.iloc[va_idx], y_share.iloc[va_idx]

        model_bl = Ridge(alpha=10.0, random_state=seed)
        model_bl.fit(X_tr.fillna(0), y_tr)
        val_pred = np.clip(model_bl.predict(X_va.fillna(0)), 0.0, 1.0)
        oof_baseline[va_idx] = val_pred
        test_baseline += np.clip(model_bl.predict(X_test.fillna(0)), 0.0, 1.0) / 5.0

    bl_metrics = evaluate_metrics(y_share.values, oof_baseline)
    print(f">> Baseline Ridge OOF RMSE: {bl_metrics['rmse']:.5f} | Leaderboard Score (1-RMSE): {bl_metrics['leaderboard_score']:.5f} <<", flush=True)
    save_submission(test_ids, test_baseline, output_path=str(ROOT / "submissions/sub_baseline.csv"))

    # -------------------------------------------------------------
    # Step 2: Two-Stage Hurdle LightGBM
    # -------------------------------------------------------------
    print(f"\n[4/6] Training Two-Stage LightGBM Hurdle (Seed: {seed})...", flush=True)
    oof_share_lgb, test_share_lgb, oof_score_lgb, test_score_lgb, lgb_metrics = train_hurdle_lgb_cv(
        X, y_binary, y_share, X_test, seed=seed
    )
    save_submission(
        test_ids, test_share_lgb, test_score_lgb,
        output_path=str(ROOT / "submissions/sub_hurdle_lgb.csv")
    )

    # -------------------------------------------------------------
    # Step 3: Two-Stage Hurdle XGBoost & CatBoost
    # -------------------------------------------------------------
    print(f"\n[5/6] Training Two-Stage XGBoost & CatBoost Hurdles (Seed: {seed})...", flush=True)
    
    oof_share_xgb, test_share_xgb, oof_score_xgb, test_score_xgb, xgb_metrics = train_hurdle_xgb_cv(
        X, y_binary, y_share, X_test, seed=seed
    )
    save_submission(
        test_ids, test_share_xgb, test_score_xgb,
        output_path=str(ROOT / "submissions/sub_hurdle_xgb.csv")
    )

    if not args.skip_cb:
        oof_share_cb, test_share_cb, oof_score_cb, test_score_cb, cb_metrics = train_hurdle_catboost_cv(
            X, y_binary, y_share, X_test, seed=seed
        )
        save_submission(
            test_ids, test_share_cb, test_score_cb,
            output_path=str(ROOT / "submissions/sub_hurdle_catboost.csv")
        )
    else:
        print("  Skipping CatBoost as requested.")
        oof_share_cb = oof_share_lgb.copy()
        test_share_cb = test_share_lgb.copy()
        oof_score_cb = oof_score_lgb.copy()
        test_score_cb = test_score_lgb.copy()
        cb_metrics = lgb_metrics

    # Cache OOF arrays
    np.save(ROOT / "oof/oof_share_lgb.npy", oof_share_lgb)
    np.save(ROOT / "oof/test_share_lgb.npy", test_share_lgb)
    np.save(ROOT / "oof/oof_score_lgb.npy", oof_score_lgb)
    np.save(ROOT / "oof/test_score_lgb.npy", test_score_lgb)

    np.save(ROOT / "oof/oof_share_xgb.npy", oof_share_xgb)
    np.save(ROOT / "oof/test_share_xgb.npy", test_share_xgb)
    np.save(ROOT / "oof/oof_score_xgb.npy", oof_score_xgb)
    np.save(ROOT / "oof/test_score_xgb.npy", test_score_xgb)

    np.save(ROOT / "oof/oof_share_cb.npy", oof_share_cb)
    np.save(ROOT / "oof/test_share_cb.npy", test_share_cb)
    np.save(ROOT / "oof/oof_score_cb.npy", oof_score_cb)
    np.save(ROOT / "oof/test_score_cb.npy", test_score_cb)

    # -------------------------------------------------------------
    # Step 4: Multi-Model Ensembling & Blending
    # -------------------------------------------------------------
    print("\n[6/6] Multi-Model Hurdle Blending & Submission Generation...", flush=True)
    
    # 1. Equal-weights Hurdle Ensemble
    oof_share_equal = (oof_share_lgb + oof_share_xgb + oof_share_cb) / 3.0
    test_share_equal = (test_share_lgb + test_share_xgb + test_share_cb) / 3.0
    oof_score_equal = (oof_score_lgb + oof_score_xgb + oof_score_cb) / 3.0
    test_score_equal = (test_score_lgb + test_score_xgb + test_score_cb) / 3.0
    
    equal_metrics = evaluate_metrics(
        y_share.values, oof_share_equal,
        y_true_binary=y_binary.values, y_pred_score=oof_score_equal
    )
    print(
        f"  Equal Hurdle Ensemble OOF: AUC = {equal_metrics['auc']:.5f} | "
        f"RMSE = {equal_metrics['rmse']:.5f} | Score (1-RMSE) = {equal_metrics['leaderboard_score']:.5f}",
        flush=True
    )
    save_submission(
        test_ids, test_share_equal, test_score_equal,
        output_path=str(ROOT / "submissions/sub_hurdle_ensemble_equal.csv")
    )

    # 2. Optimal Weighted Hurdle Ensemble via Nelder-Mead on share RMSE
    def loss_func(weights):
        w = np.array(weights)
        w = np.maximum(w, 0)
        if w.sum() == 0:
            return 999.0
        w = w / w.sum()
        blend = w[0] * oof_share_lgb + w[1] * oof_share_xgb + w[2] * oof_share_cb
        return float(np.sqrt(np.mean((y_share.values - blend) ** 2)))

    res = minimize(loss_func, [1/3, 1/3, 1/3], method='Nelder-Mead')
    opt_w = np.maximum(res.x, 0)
    opt_w /= opt_w.sum()
    print(
        f"  Optimal Hurdle Weights: LightGBM = {opt_w[0]:.3f}, XGBoost = {opt_w[1]:.3f}, CatBoost = {opt_w[2]:.3f}",
        flush=True
    )

    oof_share_opt = opt_w[0] * oof_share_lgb + opt_w[1] * oof_share_xgb + opt_w[2] * oof_share_cb
    test_share_opt = opt_w[0] * test_share_lgb + opt_w[1] * test_share_xgb + opt_w[2] * test_share_cb
    oof_score_opt = opt_w[0] * oof_score_lgb + opt_w[1] * oof_score_xgb + opt_w[2] * oof_score_cb
    test_score_opt = opt_w[0] * test_score_lgb + opt_w[1] * test_score_xgb + opt_w[2] * test_score_cb

    opt_metrics = evaluate_metrics(
        y_share.values, oof_share_opt,
        y_true_binary=y_binary.values, y_pred_score=oof_score_opt
    )
    print(
        f"  Optimal Hurdle Ensemble OOF: AUC = {opt_metrics['auc']:.5f} | "
        f"RMSE = {opt_metrics['rmse']:.5f} | Score (1-RMSE) = {opt_metrics['leaderboard_score']:.5f}",
        flush=True
    )
    save_submission(
        test_ids, test_share_opt, test_score_opt,
        output_path=str(ROOT / "submissions/sub_hurdle_ensemble_weighted.csv")
    )

    print("\n" + "=" * 78, flush=True)
    print(f" SUMMARY OF 5-FOLD CV OOF VALIDATION RESULTS (Seed: {seed}):", flush=True)
    print("=" * 78, flush=True)
    print(f" Baseline Ridge            : RMSE = {bl_metrics['rmse']:.5f} | Score (1-RMSE) = {bl_metrics['leaderboard_score']:.5f}", flush=True)
    print(f" LightGBM Hurdle           : AUC = {lgb_metrics['auc']:.5f} | RMSE = {lgb_metrics['rmse']:.5f} | Score = {lgb_metrics['leaderboard_score']:.5f}", flush=True)
    print(f" XGBoost Hurdle            : AUC = {xgb_metrics['auc']:.5f} | RMSE = {xgb_metrics['rmse']:.5f} | Score = {xgb_metrics['leaderboard_score']:.5f}", flush=True)
    print(f" CatBoost Hurdle           : AUC = {cb_metrics['auc']:.5f} | RMSE = {cb_metrics['rmse']:.5f} | Score = {cb_metrics['leaderboard_score']:.5f}", flush=True)
    print(f" Equal Hurdle Ensemble     : AUC = {equal_metrics['auc']:.5f} | RMSE = {equal_metrics['rmse']:.5f} | Score = {equal_metrics['leaderboard_score']:.5f}", flush=True)
    print(f" Optimal Weighted Hurdle   : AUC = {opt_metrics['auc']:.5f} | RMSE = {opt_metrics['rmse']:.5f} | Score = {opt_metrics['leaderboard_score']:.5f}", flush=True)
    print("=" * 78, flush=True)
    print("Pipeline execution complete! Primary submission ready at submissions/sub_hurdle_ensemble_weighted.csv", flush=True)


if __name__ == "__main__":
    main()
