import sys
sys.path.insert(0, ".")
import numpy as np
import pandas as pd
from sklearn.model_selection import StratifiedKFold
from sklearn.metrics import root_mean_squared_error, roc_auc_score
import lightgbm as lgb
from src.feats_vtuad import window_features

# 1. Load Train and Test
train = pd.read_csv("data/raw/Train.csv")
test = pd.read_csv("data/raw/Test.csv")

y_share = train["share_added_vessel"].values
y_bin = (y_share > 0).astype(int)

# Reshape to (N, 15, 25)
tol_cols = [c for c in train.columns if "TOL" in c]
X_tr = train[tol_cols].values.reshape(-1, 15, 25)
X_te = test[tol_cols].values.reshape(-1, 15, 25)

print(f"X_tr shape: {X_tr.shape}, X_te shape: {X_te.shape}")

# Extract 141 station-invariant relative features
print("Extracting 141 station-invariant features from Train...")
F_tr = window_features(X_tr)
print(f"F_tr shape: {F_tr.shape}")

print("Extracting 141 station-invariant features from Test...")
F_te = window_features(X_te)
print(f"F_te shape: {F_te.shape}")

# 2. 5-Fold Stratified Cross-Validation on Train.csv
skf = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)

oof_prob = np.zeros(len(train))
oof_share = np.zeros(len(train))
test_prob = np.zeros(len(test))
test_share = np.zeros(len(test))

lgb_params_bin = {
    "objective": "binary",
    "metric": "auc",
    "learning_rate": 0.04,
    "num_leaves": 31,
    "min_child_samples": 20,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "verbose": -1,
    "n_jobs": 4,
    "random_state": 42
}

lgb_params_reg = {
    "objective": "regression",
    "metric": "rmse",
    "learning_rate": 0.04,
    "num_leaves": 31,
    "min_child_samples": 20,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "lambda_l2": 1.0,
    "verbose": -1,
    "n_jobs": 4,
    "random_state": 42
}

print("\n--- Training 5-Fold Two-Stage Hurdle on Train.csv with 141 Invariant Features ---")
for fold, (tr_idx, va_idx) in enumerate(skf.split(F_tr, y_bin)):
    # Stage 1: Binary Classifier
    dtrain_bin = lgb.Dataset(F_tr.iloc[tr_idx], label=y_bin[tr_idx])
    dval_bin = lgb.Dataset(F_tr.iloc[va_idx], label=y_bin[va_idx], reference=dtrain_bin)
    
    clf = lgb.train(
        lgb_params_bin, dtrain_bin, num_boost_round=1500,
        valid_sets=[dval_bin],
        callbacks=[lgb.early_stopping(50, verbose=False)]
    )
    oof_prob[va_idx] = clf.predict(F_tr.iloc[va_idx])
    test_prob += clf.predict(F_te) / 5.0
    
    # Stage 2: Conditional Regressor on positive samples
    pos_tr = tr_idx[y_share[tr_idx] > 0]
    pos_va = va_idx[y_share[va_idx] > 0]
    
    dtrain_reg = lgb.Dataset(F_tr.iloc[pos_tr], label=y_share[pos_tr])
    dval_reg = lgb.Dataset(F_tr.iloc[pos_va], label=y_share[pos_va], reference=dtrain_reg)
    
    reg = lgb.train(
        lgb_params_reg, dtrain_reg, num_boost_round=1500,
        valid_sets=[dval_reg],
        callbacks=[lgb.early_stopping(50, verbose=False)]
    )
    
    # Expected value: prob * conditional share
    cond_oof = reg.predict(F_tr.iloc[va_idx])
    oof_share[va_idx] = oof_prob[va_idx] * np.clip(cond_oof, 0.0, 1.0)
    
    cond_test = reg.predict(F_te)
    test_share += (clf.predict(F_te) * np.clip(cond_test, 0.0, 1.0)) / 5.0
    
    fold_rmse = root_mean_squared_error(y_share[va_idx], oof_share[va_idx])
    fold_auc = roc_auc_score(y_bin[va_idx], oof_prob[va_idx])
    print(f"Fold {fold+1}/5 | AUC: {fold_auc:.5f} | RMSE: {fold_rmse:.5f} | Score: {1-fold_rmse:.5f}", flush=True)

overall_rmse = root_mean_squared_error(y_share, oof_share)
overall_auc = roc_auc_score(y_bin, oof_prob)
print(f"\n>> OVERALL 5-Fold Invariant Features | AUC: {overall_auc:.5f} | OOF RMSE: {overall_rmse:.5f} | Score: {1-overall_rmse:.5f} <<", flush=True)
print(f"Test share prediction: min={test_share.min():.4f}, mean={test_share.mean():.4f}, max={test_share.max():.4f}", flush=True)
print(f"Test prob prediction : min={test_prob.min():.4f}, mean={test_prob.mean():.4f}, max={test_prob.max():.4f}", flush=True)

# Save OOF and Test numpy arrays
np.save("oof/oof_share_inv_lgb.npy", oof_share)
np.save("oof/test_share_inv_lgb.npy", test_share)
np.save("oof/oof_prob_inv_lgb.npy", oof_prob)
np.save("oof/test_prob_inv_lgb.npy", test_prob)

from src.utils import save_submission
test_ids = test["ID"].values

# Raw submission
save_submission(test_ids, test_share, test_prob, output_path="submissions/sub_invariant_lgb_raw.csv")

# Calibrated to exact vertex mean 0.1033 with 32% zeros
thresh_32 = np.percentile(test_prob, 32)
gated_share = np.where(test_prob > thresh_32, test_share, 0.0)
calibrated_share = gated_share * (0.1033 / (np.mean(gated_share) + 1e-12))
save_submission(test_ids, calibrated_share, test_prob, output_path="submissions/sub_invariant_lgb_vertex103.csv")
print("Saved submissions/sub_invariant_lgb_vertex103.csv successfully!", flush=True)
