import os
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
import lightgbm as lgb
from catboost import CatBoostRegressor, Pool
import xgboost as xgb
from src.utils import evaluate_metrics


def train_lgb_cv(
    X: pd.DataFrame,
    y_share: pd.Series,
    X_test: pd.DataFrame,
    y_score: pd.Series = None,
    n_splits: int = 5,
    seed: int = 42
):
    """
    Trains LightGBM Regressor using 5-Fold Cross-Validation for share_added_vessel.
    Objective: RMSE (L2 loss), matching the primary challenge metric 1 - RMSE.
    Fully deterministic with explicit random_state, bagging_seed, and deterministic=True.
    """
    print(f"\n========== Training LightGBM (5-Fold CV, Objective: RMSE, Seed: {seed}) ==========", flush=True)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    
    oof_preds = np.zeros(len(X))
    test_preds = np.zeros(len(X_test))
    fold_rmses = []
    
    params = {
        'objective': 'regression',
        'metric': 'rmse',
        'boosting_type': 'gbdt',
        'n_estimators': 600,
        'learning_rate': 0.05,
        'num_leaves': 31,
        'subsample': 0.8,
        'colsample_bytree': 0.7,
        'min_child_samples': 20,
        'n_jobs': 2,
        'random_state': seed,
        'feature_fraction_seed': seed,
        'bagging_seed': seed,
        'data_random_seed': seed,
        'deterministic': True,
        'verbose': -1
    }
    
    for fold, (train_idx, val_idx) in enumerate(kf.split(X, y_share)):
        X_tr, y_tr = X.iloc[train_idx], y_share.iloc[train_idx]
        X_va, y_va = X.iloc[val_idx], y_share.iloc[val_idx]
        
        model = lgb.LGBMRegressor(**params)
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_va, y_va)],
            callbacks=[lgb.early_stopping(stopping_rounds=30, verbose=False)]
        )
        
        val_pred = np.clip(model.predict(X_va), 0.0, 1.0)
        oof_preds[val_idx] = val_pred
        metrics = evaluate_metrics(y_va.values, val_pred)
        fold_rmses.append(metrics["rmse"])
        print(f"  Fold {fold+1}/{n_splits} | RMSE: {metrics['rmse']:.5f} | Score (1-RMSE): {metrics['leaderboard_score']:.5f} (Best Iter: {model.best_iteration_})", flush=True)
        
        test_pred_fold = np.clip(model.predict(X_test), 0.0, 1.0)
        test_preds += test_pred_fold / n_splits
        
    overall_metrics = evaluate_metrics(y_share.values, oof_preds)
    print(f">> LightGBM Overall OOF RMSE: {overall_metrics['rmse']:.5f} | Leaderboard Score (1-RMSE): {overall_metrics['leaderboard_score']:.5f} <<", flush=True)
    return oof_preds, test_preds, overall_metrics


def train_xgb_cv(
    X: pd.DataFrame,
    y_share: pd.Series,
    X_test: pd.DataFrame,
    y_score: pd.Series = None,
    n_splits: int = 5,
    seed: int = 42
):
    """
    Trains XGBoost Regressor using 5-Fold Cross-Validation for share_added_vessel.
    Objective: reg:squarederror.
    Fully deterministic with explicit seed and random_state.
    """
    print(f"\n========== Training XGBoost (Hist, 5-Fold CV, Objective: RMSE, Seed: {seed}) ==========", flush=True)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    
    oof_preds = np.zeros(len(X))
    test_preds = np.zeros(len(X_test))
    fold_rmses = []
    
    params = {
        'objective': 'reg:squarederror',
        'eval_metric': 'rmse',
        'tree_method': 'hist',
        'device': 'cpu',
        'n_jobs': 2,
        'learning_rate': 0.05,
        'max_depth': 6,
        'subsample': 0.8,
        'colsample_bytree': 0.7,
        'random_state': seed,
        'seed': seed,
        'n_estimators': 600,
        'early_stopping_rounds': 30
    }
    
    for fold, (train_idx, val_idx) in enumerate(kf.split(X, y_share)):
        X_tr, y_tr = X.iloc[train_idx], y_share.iloc[train_idx]
        X_va, y_va = X.iloc[val_idx], y_share.iloc[val_idx]
        
        model = xgb.XGBRegressor(**params)
        model.fit(
            X_tr, y_tr,
            eval_set=[(X_va, y_va)],
            verbose=False
        )
        
        val_pred = np.clip(model.predict(X_va), 0.0, 1.0)
        oof_preds[val_idx] = val_pred
        metrics = evaluate_metrics(y_va.values, val_pred)
        fold_rmses.append(metrics["rmse"])
        best_iter = getattr(model, 'best_iteration', 'N/A')
        print(f"  Fold {fold+1}/{n_splits} | RMSE: {metrics['rmse']:.5f} | Score (1-RMSE): {metrics['leaderboard_score']:.5f} (Best Iter: {best_iter})", flush=True)
        
        test_pred_fold = np.clip(model.predict(X_test), 0.0, 1.0)
        test_preds += test_pred_fold / n_splits
        
    overall_metrics = evaluate_metrics(y_share.values, oof_preds)
    print(f">> XGBoost Overall OOF RMSE: {overall_metrics['rmse']:.5f} | Leaderboard Score (1-RMSE): {overall_metrics['leaderboard_score']:.5f} <<", flush=True)
    return oof_preds, test_preds, overall_metrics


def train_catboost_cv(
    X: pd.DataFrame,
    y_share: pd.Series,
    X_test: pd.DataFrame,
    y_score: pd.Series = None,
    n_splits: int = 5,
    seed: int = 42
):
    """
    Trains CatBoost Regressor using 5-Fold Cross-Validation for share_added_vessel.
    Objective: RMSE with symmetric oblivious trees.
    Fully deterministic with explicit random_seed.
    """
    print(f"\n========== Training CatBoost (5-Fold CV, Objective: RMSE, Seed: {seed}) ==========", flush=True)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    
    oof_preds = np.zeros(len(X))
    test_preds = np.zeros(len(X_test))
    fold_rmses = []
    
    for fold, (train_idx, val_idx) in enumerate(kf.split(X, y_share)):
        X_tr, y_tr = X.iloc[train_idx], y_share.iloc[train_idx]
        X_va, y_va = X.iloc[val_idx], y_share.iloc[val_idx]
        
        train_pool = Pool(X_tr, y_tr)
        val_pool = Pool(X_va, y_va)
        
        model = CatBoostRegressor(
            loss_function='RMSE',
            eval_metric='RMSE',
            iterations=600,
            learning_rate=0.05,
            depth=6,
            random_seed=seed,
            early_stopping_rounds=30,
            verbose=False,
            thread_count=2
        )
        model.fit(train_pool, eval_set=val_pool, use_best_model=True)
        
        val_pred = np.clip(model.predict(X_va), 0.0, 1.0)
        oof_preds[val_idx] = val_pred
        metrics = evaluate_metrics(y_va.values, val_pred)
        fold_rmses.append(metrics["rmse"])
        print(f"  Fold {fold+1}/{n_splits} | RMSE: {metrics['rmse']:.5f} | Score (1-RMSE): {metrics['leaderboard_score']:.5f} (Best Iter: {model.get_best_iteration()})", flush=True)
        
        test_pred_fold = np.clip(model.predict(X_test), 0.0, 1.0)
        test_preds += test_pred_fold / n_splits
        
    overall_metrics = evaluate_metrics(y_share.values, oof_preds)
    print(f">> CatBoost Overall OOF RMSE: {overall_metrics['rmse']:.5f} | Leaderboard Score (1-RMSE): {overall_metrics['leaderboard_score']:.5f} <<", flush=True)
    return oof_preds, test_preds, overall_metrics
