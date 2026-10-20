"""Repeated K-fold harness with honest early stopping and a provenance record per run.

Usage:
  .venv/bin/python scripts/cv_harness.py --name lgb_eng_v1 --features engineered --repeats 3 --folds 5

Honest early stopping: inside each outer training fold a 10% slice is held out to choose the number of trees;
the outer validation fold is never used for any choice, so the OOF numbers carry zero selection optimism.
Output: runs/<name>_<timestamp>/{record.json, oof.npy, test.npy} (test = mean over all fold models).
"""

import argparse
import hashlib
import json
import os
import platform
import subprocess
import sys
import time
from pathlib import Path
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold, train_test_split
from sklearn.metrics import mean_squared_error
import lightgbm as lgb

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from src.features import prepare_datasets  # noqa: E402
from src.utils import evaluate_metrics, seed_everything     # noqa: E402

T_SHARE = "share_added_vessel"
T_SCORE = "score_added_vessel"


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest() if Path(p).exists() else "none"


def git_state():
    try:
        c = subprocess.run(["git", "rev-parse", "HEAD"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        d = subprocess.run(["git", "status", "--porcelain", "--", "src", "scripts/cv_harness.py"], cwd=ROOT, capture_output=True, text=True).stdout.strip()
        return c, bool(d)
    except Exception:
        return None, None


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--name", required=True, help="Unique identifier for the experiment run")
    ap.add_argument("--features", choices=["raw", "engineered"], default="engineered")
    ap.add_argument("--repeats", type=int, default=3)
    ap.add_argument("--folds", type=int, default=5)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--lr", type=float, default=0.03)
    ap.add_argument("--leaves", type=int, default=31)
    ap.add_argument("--n_jobs", type=int, default=2)
    a = ap.parse_args()

    train_path = ROOT / "data/raw/Train.csv"
    test_path = ROOT / "data/raw/Test.csv"

    if not train_path.exists() or not test_path.exists():
        print(f"Dataset files not found in data/raw/. Please ensure Train.csv and Test.csv are placed in data/raw/.")
        sys.exit(1)

    train = pd.read_csv(train_path)
    test = pd.read_csv(test_path)
    
    if T_SHARE not in train.columns:
        print(f"Target column '{T_SHARE}' not found in {train_path}. Check data format.")
        sys.exit(1)
        
    y = train[T_SHARE].values

    print(f"Running CV Harness for {a.name} (Features: {a.features}, Repeats: {a.repeats}, Folds: {a.folds}, Seed: {a.seed})")
    seed_everything(a.seed)

    if a.features == "engineered":
        ftr = prepare_datasets(train)
        fte = prepare_datasets(test, is_test=True)
        drop_cols = ["ID", T_SHARE, T_SCORE]
        cols = [c for c in ftr.columns if c not in drop_cols]
        X, Xt = ftr[cols].values, fte[cols].values
    else:
        drop_cols = ["ID", T_SHARE, T_SCORE]
        cols = [c for c in train.columns if c not in drop_cols]
        X, Xt = train[cols].values, test[cols].values

    params = dict(
        n_estimators=1000,
        learning_rate=a.lr,
        num_leaves=a.leaves,
        min_child_samples=20,
        subsample=0.8,
        colsample_bytree=0.7,
        objective="regression",
        metric="rmse",
        random_state=a.seed,
        feature_fraction_seed=a.seed,
        bagging_seed=a.seed,
        data_random_seed=a.seed,
        deterministic=True,
        verbose=-1,
        n_jobs=a.n_jobs
    )

    oofs, tests, per_repeat, iters = [], [], [], []
    t0 = time.time()

    for r in range(a.repeats):
        seed_r = a.seed + 100 * r
        kf = KFold(n_splits=a.folds, shuffle=True, random_state=seed_r)
        oof_r = np.zeros(len(X))
        test_r = np.zeros(len(Xt))

        for fold, (tr_idx, va_idx) in enumerate(kf.split(X, y)):
            X_tr_full, y_tr_full = X[tr_idx], y[tr_idx]
            X_va, y_va = X[va_idx], y[va_idx]

            # Honest early stopping on an inner 10% split
            X_sub_tr, X_sub_val, y_sub_tr, y_sub_val = train_test_split(
                X_tr_full, y_tr_full, test_size=0.10, random_state=seed_r + fold
            )
            
            dtrain = lgb.Dataset(X_sub_tr, label=y_sub_tr, free_raw_data=False)
            dval = lgb.Dataset(X_sub_val, label=y_sub_val, reference=dtrain, free_raw_data=False)
            
            booster = lgb.train(
                params,
                dtrain,
                valid_sets=[dval],
                callbacks=[lgb.early_stopping(50, verbose=False)]
            )
            
            best_n = booster.best_iteration or 100
            iters.append(best_n)

            # Refit on the full outer training set with exactly best_n trees
            p_refit = dict(params, n_estimators=best_n)
            m = lgb.LGBMRegressor(**p_refit)
            m.fit(X_tr_full, y_tr_full)

            pred_va = np.clip(m.predict(X_va), 0.0, 1.0)
            oof_r[va_idx] = pred_va
            test_r += np.clip(m.predict(Xt), 0.0, 1.0) / (a.folds * a.repeats)

        rep_rmse = float(np.sqrt(mean_squared_error(y, oof_r)))
        rep_score = 1.0 - rep_rmse
        per_repeat.append({"repeat": r, "rmse": rep_rmse, "score": rep_score})
        print(f"Repeat {r+1}/{a.repeats} complete: RMSE = {rep_rmse:.5f}, Score (1-RMSE) = {rep_score:.5f}")
        oofs.append(oof_r)

    oof_avg = np.mean(oofs, axis=0)
    final_rmse = float(np.sqrt(mean_squared_error(y, oof_avg)))
    final_score = 1.0 - final_rmse

    rmse_list = [pr["rmse"] for pr in per_repeat]
    score_list = [pr["score"] for pr in per_repeat]

    dur = time.time() - t0
    run_dir = ROOT / f"runs/{a.name}_{time.strftime('%Y%m%d_%H%M%S')}"
    run_dir.mkdir(parents=True, exist_ok=True)

    git_hash, is_dirty = git_state()
    record = {
        "name": a.name,
        "features": a.features,
        "repeats": a.repeats,
        "folds": a.folds,
        "seed": a.seed,
        "lr": a.lr,
        "leaves": a.leaves,
        "mean_best_iteration": float(np.mean(iters)),
        "per_repeat": per_repeat,
        "repeat_mean_rmse": float(np.mean(rmse_list)),
        "repeat_std_rmse": float(np.std(rmse_list)),
        "repeat_mean_score": float(np.mean(score_list)),
        "repeat_std_score": float(np.std(score_list)),
        "repeat_averaged_oof_rmse": final_rmse,
        "repeat_averaged_oof_score": final_score,
        "duration_seconds": dur,
        "host": platform.node(),
        "git_commit": git_hash,
        "git_dirty": is_dirty,
        "train_sha": sha(train_path),
        "test_sha": sha(test_path)
    }

    with open(run_dir / "record.json", "w") as f:
        json.dump(record, f, indent=2)

    np.save(run_dir / "oof.npy", oof_avg)
    np.save(run_dir / "test.npy", test_r)

    print("=" * 64)
    print(f"Run completed: {run_dir.name}")
    print(f"Repeat Mean Score : {record['repeat_mean_score']:.5f} +/- {record['repeat_std_score']:.5f}")
    print(f"OOF Averaged Score: {final_score:.5f} (RMSE: {final_rmse:.5f})")
    print(f"Provenance saved to {run_dir / 'record.json'}")
    print("=" * 64)


if __name__ == "__main__":
    main()
