import numpy as np
import pandas as pd
from sklearn.metrics import root_mean_squared_error, roc_auc_score

# Ground truth
df_train = pd.read_csv("data/raw/Train.csv")
y_share = df_train["share_added_vessel"].values
y_bin = (y_share > 0).astype(int)

# OOFs
oof_specnet = np.load("oof/oof_share_nn.npy")
prob_specnet = np.load("oof/oof_prob_nn.npy")

oof_inv_lgb = np.load("oof/oof_share_inv_lgb.npy")
prob_inv_lgb = np.load("oof/oof_prob_inv_lgb.npy")

oof_lgb_raw = np.load("oof/oof_share_lgb.npy")
oof_xgb_raw = np.load("oof/oof_share_xgb.npy")
oof_cb_raw = np.load("oof/oof_share_cb.npy")
oof_gbdt_raw = (oof_lgb_raw + oof_xgb_raw + oof_cb_raw) / 3.0

print(f"SpecNet OOF RMSE            : {root_mean_squared_error(y_share, oof_specnet):.5f}")
print(f"Invariant LightGBM OOF RMSE : {root_mean_squared_error(y_share, oof_inv_lgb):.5f}")
print(f"Raw GBDT Ensemble OOF RMSE  : {root_mean_squared_error(y_share, oof_gbdt_raw):.5f}")

# Grid search blend weights between SpecNet, Invariant LightGBM, and Raw GBDT
print("\n--- 3-Way Ensemble Search (SpecNet + Invariant LGBM + Raw GBDT) ---")
best_rmse = 999.0
best_weights = None

for w_spec in np.linspace(0.2, 0.7, 11):
    for w_inv in np.linspace(0.1, 0.6, 11):
        w_raw = 1.0 - w_spec - w_inv
        if w_raw < -1e-5:
            continue
        w_raw = max(0.0, w_raw)
        
        blend = w_spec * oof_specnet + w_inv * oof_inv_lgb + w_raw * oof_gbdt_raw
        rmse = root_mean_squared_error(y_share, blend)
        
        if rmse < best_rmse:
            best_rmse = rmse
            best_weights = (w_spec, w_inv, w_raw)

print(f"Best Weights: SpecNet={best_weights[0]:.2f}, Invariant LGBM={best_weights[1]:.2f}, Raw GBDT={best_weights[2]:.2f}")
print(f">> Best OOF RMSE: {best_rmse:.5f} | Score: {1.0 - best_rmse:.5f} <<")

# Compare 2-Way Blend: SpecNet + Invariant LightGBM only
print("\n--- 2-Way Blend Search (SpecNet + Invariant LGBM only) ---")
best_2way_rmse = 999.0
best_2way_w = None
for w_spec in np.linspace(0.1, 0.9, 17):
    w_inv = 1.0 - w_spec
    blend = w_spec * oof_specnet + w_inv * oof_inv_lgb
    rmse = root_mean_squared_error(y_share, blend)
    if rmse < best_2way_rmse:
        best_2way_rmse = rmse
        best_2way_w = w_spec
    print(f"  SpecNet {w_spec:.2f} + InvLGBM {w_inv:.2f} -> RMSE: {rmse:.5f} (Score: {1-rmse:.5f})")

print(f">> Best 2-Way Blend: SpecNet {best_2way_w:.2f} + InvLGBM {1-best_2way_w:.2f} -> RMSE: {best_2way_rmse:.5f} (Score: {1-best_2way_rmse:.5f}) <<")
