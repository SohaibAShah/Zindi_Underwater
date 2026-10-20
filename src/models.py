import os
import sys
import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
import lightgbm as lgb
from catboost import CatBoostRegressor, CatBoostClassifier, Pool
import xgboost as xgb
from src.utils import evaluate_metrics


# =====================================================================
# Two-Stage Hurdle Architecture (Recommended for Zero-Inflated Targets)
# =====================================================================

def train_hurdle_lgb_cv(
    X: pd.DataFrame,
    y_binary: pd.Series,
    y_share: pd.Series,
    X_test: pd.DataFrame,
    n_splits: int = 5,
    seed: int = 42
):
    """
    Two-Stage Hurdle Architecture with LightGBM:
    - Stage 1: Binary Classifier for vessel presence detection (P(vessel added) in [0, 1]).
      Directly optimizes LogLoss & ROC-AUC for the diagnostic metric 'score_added_vessel'.
    - Stage 2: Conditional Regressor trained on positive vessel additions (share > 0).
      Learns the true conditional energy fraction E[share | vessel added].
    - Hurdle Prediction:
        pred_share = P * S_cond
        pred_score = P
      Automatically eliminates zero-window MSE penalties on ambient background windows.
    """
    print(f"\n========== Training Two-Stage LightGBM Hurdle (5-Fold CV, Seed: {seed}) ==========", flush=True)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    
    oof_prob = np.zeros(len(X))
    oof_cond = np.zeros(len(X))
    test_prob = np.zeros(len(X_test))
    test_cond = np.zeros(len(X_test))
    
    params_clf = {
        'objective': 'binary',
        'metric': 'auc',
        'boosting_type': 'gbdt',
        'n_estimators': 700,
        'learning_rate': 0.04,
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
    
    params_reg = {
        'objective': 'regression',
        'metric': 'rmse',
        'boosting_type': 'gbdt',
        'n_estimators': 700,
        'learning_rate': 0.04,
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
        X_tr, y_tr_bin, y_tr_share = X.iloc[train_idx], y_binary.iloc[train_idx], y_share.iloc[train_idx]
        X_va, y_va_bin, y_va_share = X.iloc[val_idx], y_binary.iloc[val_idx], y_share.iloc[val_idx]
        
        # --- Stage 1: Binary Classifier ---
        clf = lgb.LGBMClassifier(**params_clf)
        clf.fit(
            X_tr, y_tr_bin,
            eval_set=[(X_va, y_va_bin)],
            callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)]
        )
        val_prob_fold = clf.predict_proba(X_va)[:, 1]
        oof_prob[val_idx] = val_prob_fold
        test_prob += clf.predict_proba(X_test)[:, 1] / n_splits
        
        # --- Stage 2: Conditional Regressor on Positive Additions ---
        pos_mask_tr = (y_tr_share > 0)
        pos_mask_va = (y_va_share > 0)
        
        reg = lgb.LGBMRegressor(**params_reg)
        reg.fit(
            X_tr[pos_mask_tr], y_tr_share[pos_mask_tr],
            eval_set=[(X_va[pos_mask_va], y_va_share[pos_mask_va])],
            callbacks=[lgb.early_stopping(stopping_rounds=40, verbose=False)]
        )
        val_cond_fold = np.clip(reg.predict(X_va), 0.0, 1.0)
        oof_cond[val_idx] = val_cond_fold
        test_cond += np.clip(reg.predict(X_test), 0.0, 1.0) / n_splits
        
        fold_hurdle = val_prob_fold * val_cond_fold
        fold_metrics = evaluate_metrics(
            y_va_share.values, fold_hurdle,
            y_true_binary=y_va_bin.values, y_pred_score=val_prob_fold
        )
        print(
            f"  Fold {fold+1}/{n_splits} | AUC: {fold_metrics['auc']:.5f} | "
            f"Hurdle RMSE: {fold_metrics['rmse']:.5f} | Leaderboard (1-RMSE): {fold_metrics['leaderboard_score']:.5f} "
            f"(Clf iter: {clf.best_iteration_}, Reg iter: {reg.best_iteration_})",
            flush=True
        )
        
    oof_share = np.clip(oof_prob * oof_cond, 0.0, 1.0)
    test_share = np.clip(test_prob * test_cond, 0.0, 1.0)
    
    overall_metrics = evaluate_metrics(
        y_share.values, oof_share,
        y_true_binary=y_binary.values, y_pred_score=oof_prob
    )
    print(
        f">> LightGBM Hurdle Overall | Stage 1 AUC: {overall_metrics['auc']:.5f} | "
        f"OOF RMSE: {overall_metrics['rmse']:.5f} | Leaderboard Score (1-RMSE): {overall_metrics['leaderboard_score']:.5f} <<",
        flush=True
    )
    return oof_share, test_share, oof_prob, test_prob, overall_metrics


def train_hurdle_catboost_cv(
    X: pd.DataFrame,
    y_binary: pd.Series,
    y_share: pd.Series,
    X_test: pd.DataFrame,
    n_splits: int = 5,
    seed: int = 42
):
    """
    Two-Stage Hurdle Architecture with CatBoost:
    - Stage 1: CatBoostClassifier (Logloss/AUC) for detection.
    - Stage 2: CatBoostRegressor (RMSE) on positive vessel additions.
    - Hurdle Prediction: P * S_cond.
    """
    print(f"\n========== Training Two-Stage CatBoost Hurdle (5-Fold CV, Seed: {seed}) ==========", flush=True)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    
    oof_prob = np.zeros(len(X))
    oof_cond = np.zeros(len(X))
    test_prob = np.zeros(len(X_test))
    test_cond = np.zeros(len(X_test))
    
    for fold, (train_idx, val_idx) in enumerate(kf.split(X, y_share)):
        X_tr, y_tr_bin, y_tr_share = X.iloc[train_idx], y_binary.iloc[train_idx], y_share.iloc[train_idx]
        X_va, y_va_bin, y_va_share = X.iloc[val_idx], y_binary.iloc[val_idx], y_share.iloc[val_idx]
        
        # Stage 1: CatBoostClassifier
        clf = CatBoostClassifier(
            loss_function='Logloss',
            eval_metric='AUC',
            iterations=700,
            learning_rate=0.04,
            depth=6,
            random_seed=seed,
            early_stopping_rounds=40,
            verbose=False,
            thread_count=2
        )
        clf.fit(Pool(X_tr, y_tr_bin), eval_set=Pool(X_va, y_va_bin), use_best_model=True)
        val_prob_fold = clf.predict_proba(X_va)[:, 1]
        oof_prob[val_idx] = val_prob_fold
        test_prob += clf.predict_proba(X_test)[:, 1] / n_splits
        
        # Stage 2: CatBoostRegressor on Positives
        pos_tr = (y_tr_share > 0)
        pos_va = (y_va_share > 0)
        
        reg = CatBoostRegressor(
            loss_function='RMSE',
            eval_metric='RMSE',
            iterations=700,
            learning_rate=0.04,
            depth=6,
            random_seed=seed,
            early_stopping_rounds=40,
            verbose=False,
            thread_count=2
        )
        reg.fit(Pool(X_tr[pos_tr], y_tr_share[pos_tr]), eval_set=Pool(X_va[pos_va], y_va_share[pos_va]), use_best_model=True)
        val_cond_fold = np.clip(reg.predict(X_va), 0.0, 1.0)
        oof_cond[val_idx] = val_cond_fold
        test_cond += np.clip(reg.predict(X_test), 0.0, 1.0) / n_splits
        
        fold_hurdle = val_prob_fold * val_cond_fold
        fold_metrics = evaluate_metrics(
            y_va_share.values, fold_hurdle,
            y_true_binary=y_va_bin.values, y_pred_score=val_prob_fold
        )
        print(
            f"  Fold {fold+1}/{n_splits} | AUC: {fold_metrics['auc']:.5f} | "
            f"Hurdle RMSE: {fold_metrics['rmse']:.5f} | Leaderboard (1-RMSE): {fold_metrics['leaderboard_score']:.5f} "
            f"(Clf iter: {clf.get_best_iteration()}, Reg iter: {reg.get_best_iteration()})",
            flush=True
        )
        
    oof_share = np.clip(oof_prob * oof_cond, 0.0, 1.0)
    test_share = np.clip(test_prob * test_cond, 0.0, 1.0)
    
    overall_metrics = evaluate_metrics(
        y_share.values, oof_share,
        y_true_binary=y_binary.values, y_pred_score=oof_prob
    )
    print(
        f">> CatBoost Hurdle Overall | Stage 1 AUC: {overall_metrics['auc']:.5f} | "
        f"OOF RMSE: {overall_metrics['rmse']:.5f} | Leaderboard Score (1-RMSE): {overall_metrics['leaderboard_score']:.5f} <<",
        flush=True
    )
    return oof_share, test_share, oof_prob, test_prob, overall_metrics


def train_hurdle_xgb_cv(
    X: pd.DataFrame,
    y_binary: pd.Series,
    y_share: pd.Series,
    X_test: pd.DataFrame,
    n_splits: int = 5,
    seed: int = 42
):
    """
    Two-Stage Hurdle Architecture with XGBoost:
    - Stage 1: XGBClassifier (binary:logistic) for vessel detection.
    - Stage 2: XGBRegressor (reg:squarederror) on positive additions.
    - Hurdle Prediction: P * S_cond.
    """
    print(f"\n========== Training Two-Stage XGBoost Hurdle (5-Fold CV, Seed: {seed}) ==========", flush=True)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    
    oof_prob = np.zeros(len(X))
    oof_cond = np.zeros(len(X))
    test_prob = np.zeros(len(X_test))
    test_cond = np.zeros(len(X_test))
    
    params_clf = {
        'objective': 'binary:logistic',
        'eval_metric': 'auc',
        'tree_method': 'hist',
        'device': 'cpu',
        'n_jobs': 2,
        'learning_rate': 0.04,
        'max_depth': 5,
        'subsample': 0.8,
        'colsample_bytree': 0.7,
        'random_state': seed,
        'seed': seed,
        'n_estimators': 700,
        'early_stopping_rounds': 40
    }
    
    params_reg = {
        'objective': 'reg:squarederror',
        'eval_metric': 'rmse',
        'tree_method': 'hist',
        'device': 'cpu',
        'n_jobs': 2,
        'learning_rate': 0.04,
        'max_depth': 5,
        'subsample': 0.8,
        'colsample_bytree': 0.7,
        'random_state': seed,
        'seed': seed,
        'n_estimators': 700,
        'early_stopping_rounds': 40
    }
    
    for fold, (train_idx, val_idx) in enumerate(kf.split(X, y_share)):
        X_tr, y_tr_bin, y_tr_share = X.iloc[train_idx], y_binary.iloc[train_idx], y_share.iloc[train_idx]
        X_va, y_va_bin, y_va_share = X.iloc[val_idx], y_binary.iloc[val_idx], y_share.iloc[val_idx]
        
        clf = xgb.XGBClassifier(**params_clf)
        clf.fit(X_tr, y_tr_bin, eval_set=[(X_va, y_va_bin)], verbose=False)
        val_prob_fold = clf.predict_proba(X_va)[:, 1]
        oof_prob[val_idx] = val_prob_fold
        test_prob += clf.predict_proba(X_test)[:, 1] / n_splits
        
        pos_tr = (y_tr_share > 0)
        pos_va = (y_va_share > 0)
        
        reg = xgb.XGBRegressor(**params_reg)
        reg.fit(X_tr[pos_tr], y_tr_share[pos_tr], eval_set=[(X_va[pos_va], y_va_share[pos_va])], verbose=False)
        val_cond_fold = np.clip(reg.predict(X_va), 0.0, 1.0)
        oof_cond[val_idx] = val_cond_fold
        test_cond += np.clip(reg.predict(X_test), 0.0, 1.0) / n_splits
        
        fold_hurdle = val_prob_fold * val_cond_fold
        fold_metrics = evaluate_metrics(
            y_va_share.values, fold_hurdle,
            y_true_binary=y_va_bin.values, y_pred_score=val_prob_fold
        )
        best_clf = getattr(clf, 'best_iteration', 'N/A')
        best_reg = getattr(reg, 'best_iteration', 'N/A')
        print(
            f"  Fold {fold+1}/{n_splits} | AUC: {fold_metrics['auc']:.5f} | "
            f"Hurdle RMSE: {fold_metrics['rmse']:.5f} | Leaderboard (1-RMSE): {fold_metrics['leaderboard_score']:.5f} "
            f"(Clf iter: {best_clf}, Reg iter: {best_reg})",
            flush=True
        )
        
    oof_share = np.clip(oof_prob * oof_cond, 0.0, 1.0)
    test_share = np.clip(test_prob * test_cond, 0.0, 1.0)
    
    overall_metrics = evaluate_metrics(
        y_share.values, oof_share,
        y_true_binary=y_binary.values, y_pred_score=oof_prob
    )
    print(
        f">> XGBoost Hurdle Overall | Stage 1 AUC: {overall_metrics['auc']:.5f} | "
        f"OOF RMSE: {overall_metrics['rmse']:.5f} | Leaderboard Score (1-RMSE): {overall_metrics['leaderboard_score']:.5f} <<",
        flush=True
    )
    return oof_share, test_share, oof_prob, test_prob, overall_metrics


# =====================================================================
# Single-Stage Continuous Regressors (Baseline / Reference)
# =====================================================================

def train_lgb_cv(
    X: pd.DataFrame,
    y_share: pd.Series,
    X_test: pd.DataFrame,
    y_score: pd.Series = None,
    n_splits: int = 5,
    seed: int = 42
):
    """Trains LightGBM Regressor using 5-Fold Cross-Validation for share_added_vessel."""
    print(f"\n========== Training Single-Stage LightGBM (5-Fold CV, Objective: RMSE, Seed: {seed}) ==========", flush=True)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    
    oof_preds = np.zeros(len(X))
    test_preds = np.zeros(len(X_test))
    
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
        print(f"  Fold {fold+1}/{n_splits} | RMSE: {metrics['rmse']:.5f} | Score (1-RMSE): {metrics['leaderboard_score']:.5f} (Best Iter: {model.best_iteration_})", flush=True)
        
        test_pred_fold = np.clip(model.predict(X_test), 0.0, 1.0)
        test_preds += test_pred_fold / n_splits
        
    overall_metrics = evaluate_metrics(y_share.values, oof_preds)
    print(f">> Single-Stage LightGBM Overall OOF RMSE: {overall_metrics['rmse']:.5f} | Leaderboard Score (1-RMSE): {overall_metrics['leaderboard_score']:.5f} <<", flush=True)
    return oof_preds, test_preds, overall_metrics


def train_xgb_cv(
    X: pd.DataFrame,
    y_share: pd.Series,
    X_test: pd.DataFrame,
    y_score: pd.Series = None,
    n_splits: int = 5,
    seed: int = 42
):
    """Trains XGBoost Regressor using 5-Fold Cross-Validation for share_added_vessel."""
    print(f"\n========== Training Single-Stage XGBoost (5-Fold CV, Objective: RMSE, Seed: {seed}) ==========", flush=True)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    
    oof_preds = np.zeros(len(X))
    test_preds = np.zeros(len(X_test))
    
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
        model.fit(X_tr, y_tr, eval_set=[(X_va, y_va)], verbose=False)
        
        val_pred = np.clip(model.predict(X_va), 0.0, 1.0)
        oof_preds[val_idx] = val_pred
        metrics = evaluate_metrics(y_va.values, val_pred)
        best_iter = getattr(model, 'best_iteration', 'N/A')
        print(f"  Fold {fold+1}/{n_splits} | RMSE: {metrics['rmse']:.5f} | Score (1-RMSE): {metrics['leaderboard_score']:.5f} (Best Iter: {best_iter})", flush=True)
        
        test_pred_fold = np.clip(model.predict(X_test), 0.0, 1.0)
        test_preds += test_pred_fold / n_splits
        
    overall_metrics = evaluate_metrics(y_share.values, oof_preds)
    print(f">> Single-Stage XGBoost Overall OOF RMSE: {overall_metrics['rmse']:.5f} | Leaderboard Score (1-RMSE): {overall_metrics['leaderboard_score']:.5f} <<", flush=True)
    return oof_preds, test_preds, overall_metrics


def train_catboost_cv(
    X: pd.DataFrame,
    y_share: pd.Series,
    X_test: pd.DataFrame,
    y_score: pd.Series = None,
    n_splits: int = 5,
    seed: int = 42
):
    """Trains CatBoost Regressor using 5-Fold Cross-Validation for share_added_vessel."""
    print(f"\n========== Training Single-Stage CatBoost (5-Fold CV, Objective: RMSE, Seed: {seed}) ==========", flush=True)
    kf = KFold(n_splits=n_splits, shuffle=True, random_state=seed)
    
    oof_preds = np.zeros(len(X))
    test_preds = np.zeros(len(X_test))
    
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
        print(f"  Fold {fold+1}/{n_splits} | RMSE: {metrics['rmse']:.5f} | Score (1-RMSE): {metrics['leaderboard_score']:.5f} (Best Iter: {model.get_best_iteration()})", flush=True)
        
        test_pred_fold = np.clip(model.predict(X_test), 0.0, 1.0)
        test_preds += test_pred_fold / n_splits
        
    overall_metrics = evaluate_metrics(y_share.values, oof_preds)
    print(f">> Single-Stage CatBoost Overall OOF RMSE: {overall_metrics['rmse']:.5f} | Leaderboard Score (1-RMSE): {overall_metrics['leaderboard_score']:.5f} <<", flush=True)
    return oof_preds, test_preds, overall_metrics
