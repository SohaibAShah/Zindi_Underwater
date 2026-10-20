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
from src.models import train_lgb_cv, train_xgb_cv, train_catboost_cv

ROOT = Path(__file__).resolve().parent


def main():
    parser = argparse.ArgumentParser(description="Underwater Vessel Noise Challenge Master Pipeline")
    parser.add_argument("--seed", type=int, default=42, help="Random seed for strict leaderboard reproducibility")
    args = parser.parse_args()
    seed = args.seed

    seed_everything(seed)
    os.makedirs(ROOT / "models", exist_ok=True)
    os.makedirs(ROOT / "submissions", exist_ok=True)
    os.makedirs(ROOT / "oof", exist_ok=True)

    print("=" * 76, flush=True)
    print("  ZINDI UNDERWATER VESSEL NOISE CHALLENGE (FRENCH EMBASSY IN SOUTH AFRICA)", flush=True)
    print("  Leaderboard Metric: 1.0 - RMSE(share_added_vessel)", flush=True)
    print("  Diagnostic Metric: ROC-AUC(score_added_vessel)", flush=True)
    print(f"  5-Fold Cross-Validation & Multi-GBDT Ensembling (Random Seed: {seed})", flush=True)
    print("=" * 76, flush=True)

    train_path = ROOT / "data/raw/Train.csv"
    test_path = ROOT / "data/raw/Test.csv"

    # Check if raw competition files exist
    if not train_path.exists() or not test_path.exists():
        print(f"\n[!] Note: data/raw/Train.csv or data/raw/Test.csv not detected yet.")
        print(f"    Expected path for Test.csv : {test_path}")
        print(f"    Expected path for Train.csv: {train_path}")
        print(f"    Generating synthetic self-test benchmark data to verify the entire pipeline...")
        
        np.random.seed(seed)
        n_tr, n_te = 200, 100
        feature_names = [f"acoustic_t{t}_f{f}" for t in range(15) for f in range(25)]
        
        base_ambient = np.random.normal(75, 8, (n_tr, 375))
        true_shares = np.random.uniform(0.0, 0.85, n_tr)
        true_shares[np.random.rand(n_tr) < 0.35] = 0.0
        true_scores = np.where(true_shares > 0.01, 1.0, 0.0)
        
        train = pd.DataFrame(base_ambient, columns=feature_names)
        train.insert(0, "ID", [f"TRAIN_{i:04d}" for i in range(n_tr)])
        train["share_added_vessel"] = true_shares
        train["score_added_vessel"] = true_scores
        
        test = pd.DataFrame(np.random.normal(75, 8, (n_te, 375)), columns=feature_names)
        test.insert(0, "ID", [f"TEST_{i:04d}" for i in range(n_te)])
        is_synthetic = True
    else:
        print("\n[1/6] Loading Raw Datasets from data/raw/...", flush=True)
        train = pd.read_csv(train_path)
        test = pd.read_csv(test_path)
        is_synthetic = False

    target_share = "share_added_vessel"
    target_score = "score_added_vessel"
    id_col = "ID"

    y_share = train[target_share].copy()
    y_score = train[target_score].copy() if target_score in train.columns else None
    test_ids = test[id_col].copy()

    print(f"Train Shape: {train.shape}", flush=True)
    print(f"Test Shape : {test.shape}", flush=True)
    print(f"share_added_vessel: min={y_share.min():.4f}, mean={y_share.mean():.4f}, max={y_share.max():.4f}", flush=True)
    if y_score is not None:
        print(f"score_added_vessel: positive presence rate = {(y_score > 0.5).mean():.4f}", flush=True)

    # -------------------------------------------------------------
    # Feature Engineering
    # -------------------------------------------------------------
    print("\n[2/6] Extracting Acoustic Physics & CPA Domain Features...", flush=True)
    train_feat = prepare_datasets(train)
    test_feat = prepare_datasets(test, is_test=True)

    drop_cols = [id_col, target_share, target_score]
    feature_cols = [c for c in train_feat.columns if c not in drop_cols]

    X = train_feat[feature_cols].copy()
    X_test = test_feat[feature_cols].copy()

    print(f"Engineered Feature Space: {X.shape[1]} features (from {375 if len(feature_cols) > 375 else len(feature_cols)} acoustic inputs)", flush=True)

    # -------------------------------------------------------------
    # Step 1: Baseline Physical Excess-Energy / Ridge Regressor (5-Fold CV)
    # -------------------------------------------------------------
    print(f"\n[3/6] Running Baseline Model (5-Fold CV, Seed: {seed})...", flush=True)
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

    # -------------------------------------------------------------
    # Step 2: 5-Fold LightGBM
    # -------------------------------------------------------------
    print(f"\n[4/6] Running 5-Fold LightGBM (Seed: {seed})...", flush=True)
    oof_lgb, test_lgb, lgb_metrics = train_lgb_cv(X, y_share, X_test, seed=seed)

    # -------------------------------------------------------------
    # Step 3: 5-Fold XGBoost & CatBoost
    # -------------------------------------------------------------
    print(f"\n[5/6] Running 5-Fold XGBoost and CatBoost (Seed: {seed})...", flush=True)
    oof_xgb, test_xgb, xgb_metrics = train_xgb_cv(X, y_share, X_test, seed=seed)
    oof_cb, test_cb, cb_metrics = train_catboost_cv(X, y_share, X_test, seed=seed)

    # Cache OOF and Test predictions
    np.save(ROOT / "oof/oof_bl.npy", oof_baseline)
    np.save(ROOT / "oof/test_bl.npy", test_baseline)
    np.save(ROOT / "oof/oof_lgb.npy", oof_lgb)
    np.save(ROOT / "oof/test_lgb.npy", test_lgb)
    np.save(ROOT / "oof/oof_xgb.npy", oof_xgb)
    np.save(ROOT / "oof/test_xgb.npy", test_xgb)
    np.save(ROOT / "oof/oof_cb.npy", oof_cb)
    np.save(ROOT / "oof/test_cb.npy", test_cb)

    # -------------------------------------------------------------
    # Step 4: Multi-Model Ensembling & Blending
    # -------------------------------------------------------------
    print("\n[6/6] Multi-Model Blending & Submission Generation...", flush=True)
    
    # 1. Equal weights ensemble
    oof_equal = (oof_lgb + oof_xgb + oof_cb) / 3.0
    test_equal = (test_lgb + test_xgb + test_cb) / 3.0
    equal_metrics = evaluate_metrics(y_share.values, oof_equal)
    print(f"Equal Ensemble OOF RMSE: {equal_metrics['rmse']:.5f} | Score (1-RMSE): {equal_metrics['leaderboard_score']:.5f}", flush=True)

    # 2. Optimal weighted ensemble via Nelder-Mead (constrained to sum=1, w >= 0)
    def loss_func(weights):
        w = np.array(weights)
        w = np.maximum(w, 0)
        if w.sum() == 0:
            return 999.0
        w = w / w.sum()
        blend = w[0] * oof_lgb + w[1] * oof_xgb + w[2] * oof_cb
        return float(np.sqrt(np.mean((y_share.values - blend) ** 2)))

    res = minimize(loss_func, [1/3, 1/3, 1/3], method='Nelder-Mead')
    opt_w = np.maximum(res.x, 0)
    opt_w /= opt_w.sum()
    print(f"Optimal Ensemble Weights: LightGBM={opt_w[0]:.3f}, XGBoost={opt_w[1]:.3f}, CatBoost={opt_w[2]:.3f}", flush=True)

    oof_opt = opt_w[0] * oof_lgb + opt_w[1] * oof_xgb + opt_w[2] * oof_cb
    test_opt = opt_w[0] * test_lgb + opt_w[1] * test_xgb + opt_w[2] * test_cb
    opt_metrics = evaluate_metrics(y_share.values, oof_opt)
    print(f"Optimal Weighted Ensemble OOF RMSE: {opt_metrics['rmse']:.5f} | Score (1-RMSE): {opt_metrics['leaderboard_score']:.5f}", flush=True)

    # Export Submissions
    sub_suffix = "_synthetic.csv" if is_synthetic else ".csv"
    save_submission(test_ids, test_baseline, output_path=str(ROOT / f"submissions/sub_baseline{sub_suffix}"))
    save_submission(test_ids, test_lgb, output_path=str(ROOT / f"submissions/sub_lgb_5fold{sub_suffix}"))
    save_submission(test_ids, test_xgb, output_path=str(ROOT / f"submissions/sub_xgb_5fold{sub_suffix}"))
    save_submission(test_ids, test_cb, output_path=str(ROOT / f"submissions/sub_catboost_5fold{sub_suffix}"))
    save_submission(test_ids, test_equal, output_path=str(ROOT / f"submissions/sub_ensemble_equal{sub_suffix}"))
    save_submission(test_ids, test_opt, output_path=str(ROOT / f"submissions/sub_ensemble_weighted{sub_suffix}"))

    print("\n" + "=" * 76, flush=True)
    print(f" SUMMARY OF 5-FOLD CV OOF VALIDATION RESULTS (Seed: {seed}):", flush=True)
    print("=" * 76, flush=True)
    print(f" Baseline Ridge            : RMSE = {bl_metrics['rmse']:.5f} | Score (1-RMSE) = {bl_metrics['leaderboard_score']:.5f}", flush=True)
    print(f" 5-Fold XGBoost            : RMSE = {xgb_metrics['rmse']:.5f} | Score (1-RMSE) = {xgb_metrics['leaderboard_score']:.5f}", flush=True)
    print(f" 5-Fold CatBoost           : RMSE = {cb_metrics['rmse']:.5f} | Score (1-RMSE) = {cb_metrics['leaderboard_score']:.5f}", flush=True)
    print(f" 5-Fold LightGBM           : RMSE = {lgb_metrics['rmse']:.5f} | Score (1-RMSE) = {lgb_metrics['leaderboard_score']:.5f}", flush=True)
    print(f" Equal Ensemble (LGB+XGB+CB): RMSE = {equal_metrics['rmse']:.5f} | Score (1-RMSE) = {equal_metrics['leaderboard_score']:.5f}", flush=True)
    print(f" Optimal Weighted Ensemble : RMSE = {opt_metrics['rmse']:.5f} | Score (1-RMSE) = {opt_metrics['leaderboard_score']:.5f}", flush=True)
    print("=" * 76, flush=True)
    print("Pipeline execution complete!", flush=True)


if __name__ == "__main__":
    main()
