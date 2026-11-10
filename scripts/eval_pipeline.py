import sys
sys.path.insert(0, ".")
import numpy as np
import pandas as pd
from sklearn.metrics import root_mean_squared_error, roc_auc_score
from scipy.stats import rankdata
import lightgbm as lgb
from src.feats_vtuad import window_features, _q

print("1. Loading synth_s2.npz (100,000 windows)...", flush=True)
d = np.load("data/processed/synth/synth_s2.npz", allow_pickle=False)
N = 100000
X = d["X"][:N] # (N, 15, 25)
y_true = d["y"][:N].astype(np.float64)
stations = d["station"][:N]
y_bin = (y_true > 0).astype(int)

print(f"Data loaded: N={N}, True share mean={y_true.mean():.4f}, Zeros={np.mean(y_true==0)*100:.1f}%")

# Compute base physical estimator
E = 10 ** (X.astype(np.float64) / 10)
present = np.isfinite(X).all(axis=2)
tot_E = np.nansum(E, axis=(1, 2))

SHIP_BANDS = slice(3, 16) # 63 Hz to 1000 Hz
Xc = X - np.nanmedian(X, axis=1, keepdims=True)
ship_env = np.nanmean(Xc[:, :, SHIP_BANDS], axis=2, keepdims=True)
num = np.nansum(Xc * ship_env, axis=1)
den = np.sqrt(np.nansum(Xc ** 2, axis=1) * np.nansum(ship_env ** 2, axis=1) + 1e-12)
corr = num / den
co_move = np.nanmean(corr[:, SHIP_BANDS], axis=1)

min_E_ship = np.nansum(E[:, :, SHIP_BANDS], axis=2)
min_E_ship_clean = np.where(present, min_E_ship, np.nan)
min_E_ship_3d = min_E_ship_clean[:, :, None]
max_ship = np.nanmax(min_E_ship_clean, axis=1)

# Base physical estimator with optimal params: q=0.30, tau=2.0 dB, off=0.20, shrink=0.35
q = 0.30
E_bg = _q(E, q, axis=1)[:, None, :]
E_add = np.maximum(0.0, E - E_bg)
raw_share = np.nansum(E_add, axis=(1, 2)) / (tot_E + 1e-12)

bg_ship = _q(min_E_ship_3d, q, axis=1)[:, 0]
hump_ratio = max_ship / (bg_ship + 1e-12)
hump_db = 10.0 * np.log10(hump_ratio + 1e-12)

# Physical predictions
y_phys = np.where(hump_db >= 2.0, np.clip((raw_share - 0.20) * 0.35, 0.0, 1.0), 0.0)
phys_rmse = root_mean_squared_error(y_true, y_phys)
print(f"\n[Pure Physical Estimator] Score: {1.0 - phys_rmse:.5f} (RMSE: {phys_rmse:.5f}), Zeros: {np.mean(y_phys==0)*100:.1f}%, Pred Mean: {y_phys.mean():.4f}")

# Extract physical relative features
print("\n2. Extracting relative physical features from X...", flush=True)
feats_df = window_features(X)
feats_df["phys_raw_share"] = raw_share.astype(np.float32)
feats_df["phys_hump_db"] = hump_db.astype(np.float32)
feats_df["phys_co_move"] = co_move.astype(np.float32)
feats_df["phys_pred"] = y_phys.astype(np.float32)

feature_cols = list(feats_df.columns)
print(f"Total features: {len(feature_cols)}")

# Target residual
y_residual = y_true - y_phys

# Leave-Station-Out Cross-Validation
unique_stations = np.unique(stations)
print(f"\n3. Evaluating Leave-Station-Out CV across {len(unique_stations)} stations...", flush=True)

oof_score_clf = np.zeros(N, dtype=np.float32)
oof_pred_residual = np.zeros(N, dtype=np.float32)
oof_pred_direct = np.zeros(N, dtype=np.float32)

clf_params = {
    "objective": "binary",
    "metric": "auc",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "verbose": -1,
    "random_state": 42,
    "n_jobs": 4
}

reg_params = {
    "objective": "regression",
    "metric": "rmse",
    "learning_rate": 0.05,
    "num_leaves": 31,
    "feature_fraction": 0.8,
    "bagging_fraction": 0.8,
    "bagging_freq": 1,
    "verbose": -1,
    "random_state": 42,
    "n_jobs": 4
}

for fold, test_st in enumerate(unique_stations):
    trn_idx = stations != test_st
    val_idx = stations == test_st
    
    X_trn, X_val = feats_df.iloc[trn_idx], feats_df.iloc[val_idx]
    y_trn_bin, y_val_bin = y_bin[trn_idx], y_bin[val_idx]
    y_trn_res, y_val_res = y_residual[trn_idx], y_residual[val_idx]
    y_trn_true, y_val_true = y_true[trn_idx], y_true[val_idx]
    
    # 1. Classifier for score_added_vessel (detection evidence)
    clf = lgb.LGBMClassifier(**clf_params, n_estimators=300)
    clf.fit(X_trn, y_trn_bin, eval_set=[(X_val, y_val_bin)], callbacks=[lgb.early_stopping(30, verbose=False)])
    oof_score_clf[val_idx] = clf.predict_proba(X_val)[:, 1]
    
    # 2. Residual Regressor
    reg_res = lgb.LGBMRegressor(**reg_params, n_estimators=300)
    reg_res.fit(X_trn, y_trn_res, eval_set=[(X_val, y_val_res)], callbacks=[lgb.early_stopping(30, verbose=False)])
    oof_pred_residual[val_idx] = reg_res.predict(X_val)
    
    # 3. Direct Regressor (for comparison)
    reg_dir = lgb.LGBMRegressor(**reg_params, n_estimators=300)
    reg_dir.fit(X_trn, y_trn_true, eval_set=[(X_val, y_val_true)], callbacks=[lgb.early_stopping(30, verbose=False)])
    oof_pred_direct[val_idx] = reg_dir.predict(X_val)
    
    val_auc = roc_auc_score(y_val_bin, oof_score_clf[val_idx])
    val_comb = np.clip(y_phys[val_idx] + oof_pred_residual[val_idx], 0.0, 1.0)
    val_score = 1.0 - root_mean_squared_error(y_val_true, val_comb)
    print(f"Station {test_st:20s}: AUC={val_auc:.4f}, ResModel Score={val_score:.4f} (Direct: {1.0 - root_mean_squared_error(y_val_true, oof_pred_direct[val_idx]):.4f})", flush=True)

# Overall OOF Metrics
oof_auc = roc_auc_score(y_bin, oof_score_clf)
print("\n" + "="*80)
print(f"Overall OOF Diagnostic AUC (score_added_vessel): {oof_auc:.5f}")

# Model 1: Direct Regressor
direct_rmse = root_mean_squared_error(y_true, oof_pred_direct)
print(f"Model 1 (Direct GBDT) Score: {1.0 - direct_rmse:.5f} (RMSE: {direct_rmse:.5f}) | Pred Mean: {oof_pred_direct.mean():.4f}")

# Model 2: Physical + Residual
y_pred_res = np.clip(y_phys + oof_pred_residual, 0.0, 1.0)
res_rmse = root_mean_squared_error(y_true, y_pred_res)
print(f"Model 2 (Physical + Residual) Score: {1.0 - res_rmse:.5f} (RMSE: {res_rmse:.5f}) | Pred Mean: {y_pred_res.mean():.4f}")

# Model 3: Hurdle Gated (Physical + Residual gated by Classifier)
for p_thresh in [0.2, 0.3, 0.4, 0.5]:
    y_gated = np.where(oof_score_clf >= p_thresh, y_pred_res, 0.0)
    gated_rmse = root_mean_squared_error(y_true, y_gated)
    print(f"Model 3 (Hurdle p_thresh={p_thresh:.1f}) Score: {1.0 - gated_rmse:.5f} (RMSE: {gated_rmse:.5f}) | Zeros: {np.mean(y_gated==0)*100:.1f}%, Mean: {y_gated.mean():.4f}")
print("="*80)
