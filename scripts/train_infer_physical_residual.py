import sys
sys.path.insert(0, ".")
from pathlib import Path
import time
import numpy as np
import pandas as pd
from sklearn.metrics import root_mean_squared_error, roc_auc_score
from scipy.stats import rankdata
import lightgbm as lgb
from src.feats_vtuad import window_features, _q

ROOT = Path(__file__).resolve().parents[1]
t0 = time.time()

print("="*80)
print("TRAINING & INFERENCE: PHYSICAL ESTIMATOR + RESIDUAL GBDT ENSEMBLE")
print("="*80)

# 1. Load Synthetic Dataset (Faithful SA Backgrounds + Real VTUAD Passages)
print("\n[Step 1/5] Loading 100,000 windows from data/processed/synth/synth_s2.npz...", flush=True)
d = np.load(ROOT / "data/processed/synth/synth_s2.npz", allow_pickle=False)
N = 100000
X_trn_raw = d["X"][:N] # (N, 15, 25)
y_trn_true = d["y"][:N].astype(np.float64)
stations_trn = d["station"][:N]
y_trn_bin = (y_trn_true > 0).astype(int)
print(f"Loaded train: N={N}, True share mean={y_trn_true.mean():.4f}, Zeros={np.mean(y_trn_true==0)*100:.1f}%")

# 2. Load Test.csv
print("\n[Step 2/5] Loading data/raw/Test.csv...", flush=True)
test_df = pd.read_csv(ROOT / "data/raw/Test.csv")
test_ids = test_df["ID"].values
data_cols = [c for c in test_df.columns if c != "ID"]
X_tst_raw = test_df[data_cols].to_numpy(dtype=np.float64).reshape(-1, 15, 25)
N_test = len(test_df)
print(f"Loaded test: N={N_test} windows.")

# Helper to compute physical baseline on any (N, 15, 25) array
def compute_physical_baseline(X):
    E = 10.0 ** (X.astype(np.float64) / 10.0)
    present = np.isfinite(X).all(axis=2)
    tot_E = np.nansum(E, axis=(1, 2))
    
    q = 0.30
    E_bg = _q(E, q, axis=1)[:, None, :]
    E_add = np.maximum(0.0, E - E_bg)
    raw_share = np.nansum(E_add, axis=(1, 2)) / (tot_E + 1e-12)
    
    SHIP_BANDS = slice(3, 16)
    min_E_ship = np.nansum(E[:, :, SHIP_BANDS], axis=2)
    min_E_ship_clean = np.where(present, min_E_ship, np.nan)
    min_E_ship_3d = min_E_ship_clean[:, :, None]
    
    bg_ship = _q(min_E_ship_3d, q, axis=1)[:, 0]
    max_ship = np.nanmax(min_E_ship_clean, axis=1)
    hump_ratio = max_ship / (bg_ship + 1e-12)
    hump_db = 10.0 * np.log10(hump_ratio + 1e-12)
    
    Xc = X - np.nanmedian(X, axis=1, keepdims=True)
    ship_env = np.nanmean(Xc[:, :, SHIP_BANDS], axis=2, keepdims=True)
    num = np.nansum(Xc * ship_env, axis=1)
    den = np.sqrt(np.nansum(Xc ** 2, axis=1) * np.nansum(ship_env ** 2, axis=1) + 1e-12)
    corr = num / den
    co_move = np.nanmean(corr[:, SHIP_BANDS], axis=1)
    
    # Base physical share prediction
    y_phys = np.where(hump_db >= 2.0, np.clip((raw_share - 0.20) * 0.35, 0.0, 1.0), 0.0)
    
    return {
        "raw_share": raw_share,
        "hump_db": hump_db,
        "co_move": co_move,
        "y_phys": y_phys
    }

print("\n[Step 3/5] Extracting relative physical features for Train & Test...", flush=True)
phys_trn = compute_physical_baseline(X_trn_raw)
phys_tst = compute_physical_baseline(X_tst_raw)

feats_trn = window_features(X_trn_raw)
feats_trn["phys_raw_share"] = phys_trn["raw_share"].astype(np.float32)
feats_trn["phys_hump_db"] = phys_trn["hump_db"].astype(np.float32)
feats_trn["phys_co_move"] = phys_trn["co_move"].astype(np.float32)
feats_trn["phys_pred"] = phys_trn["y_phys"].astype(np.float32)

feats_tst = window_features(X_tst_raw)
feats_tst["phys_raw_share"] = phys_tst["raw_share"].astype(np.float32)
feats_tst["phys_hump_db"] = phys_tst["hump_db"].astype(np.float32)
feats_tst["phys_co_move"] = phys_tst["co_move"].astype(np.float32)
feats_tst["phys_pred"] = phys_tst["y_phys"].astype(np.float32)

print(f"Features ready: {feats_trn.shape[1]} features extracted in {time.time() - t0:.1f}s.")

# Target residuals
y_trn_residual = y_trn_true - phys_trn["y_phys"]

# 4. Leave-Station-Out Training & Test Inference
print("\n[Step 4/5] Training 8-Fold Leave-Station-Out Models and Predicting on Test...", flush=True)
unique_stations = np.unique(stations_trn)

oof_clf_prob = np.zeros(N, dtype=np.float32)
oof_residual_pred = np.zeros(N, dtype=np.float32)

test_clf_prob_folds = np.zeros((len(unique_stations), N_test), dtype=np.float32)
test_residual_pred_folds = np.zeros((len(unique_stations), N_test), dtype=np.float32)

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
    trn_idx = stations_trn != test_st
    val_idx = stations_trn == test_st
    
    X_tr, X_va = feats_trn.iloc[trn_idx], feats_trn.iloc[val_idx]
    y_tr_b, y_va_b = y_trn_bin[trn_idx], y_trn_bin[val_idx]
    y_tr_r, y_va_r = y_trn_residual[trn_idx], y_trn_residual[val_idx]
    
    # 1. Detection Classifier
    clf = lgb.LGBMClassifier(**clf_params, n_estimators=300)
    clf.fit(X_tr, y_tr_b, eval_set=[(X_va, y_va_b)], callbacks=[lgb.early_stopping(30, verbose=False)])
    oof_clf_prob[val_idx] = clf.predict_proba(X_va)[:, 1]
    test_clf_prob_folds[fold] = clf.predict_proba(feats_tst)[:, 1]
    
    # 2. Residual Regressor
    reg = lgb.LGBMRegressor(**reg_params, n_estimators=300)
    reg.fit(X_tr, y_tr_r, eval_set=[(X_va, y_va_r)], callbacks=[lgb.early_stopping(30, verbose=False)])
    oof_residual_pred[val_idx] = reg.predict(X_va)
    test_residual_pred_folds[fold] = reg.predict(feats_tst)
    
    v_auc = roc_auc_score(y_va_b, oof_clf_prob[val_idx])
    v_pred = np.clip(phys_trn["y_phys"][val_idx] + oof_residual_pred[val_idx], 0.0, 1.0)
    v_score = 1.0 - root_mean_squared_error(y_trn_true[val_idx], v_pred)
    print(f"  Fold {fold+1}/{len(unique_stations)} Held-out {test_st:20s}: AUC={v_auc:.4f}, Score={v_score:.4f}", flush=True)

# Save OOF predictions
oof_dir = ROOT / "oof"
oof_dir.mkdir(exist_ok=True)
np.savez_compressed(oof_dir / "oof_physical_residual.npz", 
                    oof_clf_prob=oof_clf_prob, 
                    oof_residual_pred=oof_residual_pred,
                    y_phys=phys_trn["y_phys"],
                    y_true=y_trn_true,
                    stations=stations_trn)

# Evaluate Overall OOF
overall_auc = roc_auc_score(y_trn_bin, oof_clf_prob)
oof_y_comb = np.clip(phys_trn["y_phys"] + oof_residual_pred, 0.0, 1.0)
overall_score_raw = 1.0 - root_mean_squared_error(y_trn_true, oof_y_comb)
print("\n" + "="*80)
print(f"Overall OOF Diagnostic AUC: {overall_auc:.5f}")
print(f"Overall OOF Ungated Score: {overall_score_raw:.5f}")

# Find best hurdle threshold on OOF
best_h_score = overall_score_raw
best_p = 0.0
for p in np.arange(0.1, 0.65, 0.05):
    gated = np.where(oof_clf_prob >= p, oof_y_comb, 0.0)
    sc = 1.0 - root_mean_squared_error(y_trn_true, gated)
    if sc > best_h_score:
        best_h_score = sc
        best_p = p

print(f"Optimal Hurdle Threshold on OOF: p_thresh={best_p:.2f} -> Score: {best_h_score:.5f}")
print("="*80)

# [Step 5/5] Ensemble Test Predictions
print("\n[Step 5/5] Ensembling Test Predictions...", flush=True)
avg_test_clf_prob = np.mean(test_clf_prob_folds, axis=0)
avg_test_residual = np.mean(test_residual_pred_folds, axis=0)

test_y_comb = np.clip(phys_tst["y_phys"] + avg_test_residual, 0.0, 1.0)
test_y_final = np.where(avg_test_clf_prob >= best_p, test_y_comb, 0.0)

# Ensure score_added_vessel is diagnostic probability
sub_df = pd.DataFrame({
    "ID": test_ids,
    "share_added_vessel": np.round(test_y_final, 6),
    "score_added_vessel": np.round(avg_test_clf_prob, 6)
})

out_file = ROOT / "submissions/sub_physical_residual_lgb_v1.csv"
sub_df.to_csv(out_file, index=False)
print(f"Saved submission to: {out_file}")
print(f"Test share mean: {sub_df['share_added_vessel'].mean():.4f}")
print(f"Test zeros %: {(sub_df['share_added_vessel'] == 0).mean() * 100:.1f}%")
print(f"Test diagnostic score mean: {sub_df['score_added_vessel'].mean():.4f}")
print(f"Total time elapsed: {time.time() - t0:.1f}s")
print("Done!")
