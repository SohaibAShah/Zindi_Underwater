import numpy as np
import pandas as pd
from sklearn.metrics import root_mean_squared_error, roc_auc_score

# Load ground truth
df_train = pd.read_csv("data/raw/Train.csv")
y_share = df_train["share_added_vessel"].values
y_score = (y_share > 0).astype(float)

# Load OOFs
oof_lgb = np.load("oof/oof_share_lgb.npy")
oof_xgb = np.load("oof/oof_share_xgb.npy")
oof_cb = np.load("oof/oof_share_cb.npy")
oof_nn = np.load("oof/oof_share_nn.npy")

prob_lgb = np.load("oof/oof_score_lgb.npy")
prob_xgb = np.load("oof/oof_score_xgb.npy")
prob_cb = np.load("oof/oof_score_cb.npy")
prob_nn = np.load("oof/oof_prob_nn.npy")

oof_gbdt = (oof_lgb + oof_xgb + oof_cb) / 3.0
prob_gbdt = (prob_lgb + prob_xgb + prob_cb) / 3.0

print(f"Train True Zero %: {np.mean(y_share == 0.0) * 100:.2f}%")
print(f"Train Mean Share : {np.mean(y_share):.5f}")

# Test different ensemble blends with unified zero-gating
print("\n--- Unified Hurdle Optimization ---")
for w_nn in [0.30, 0.50, 0.60, 0.70, 0.85]:
    w_gbdt = 1.0 - w_nn
    blend_share_raw = w_gbdt * oof_gbdt + w_nn * oof_nn
    blend_prob = w_gbdt * prob_gbdt + w_nn * prob_nn
    
    auc = roc_auc_score(y_score, blend_prob)
    
    # Try different zero gating percentiles
    best_pct = 0
    best_rmse = 999.0
    for pct in [0, 20, 25, 30, 32, 35, 40, 45]:
        thresh = np.percentile(blend_prob, pct)
        gated = np.where(blend_prob > thresh, blend_share_raw, 0.0)
        # Calibrate mean to train mean for OOF comparison
        gated_cal = gated * (np.mean(y_share) / np.mean(gated))
        rmse = root_mean_squared_error(y_share, gated_cal)
        if rmse < best_rmse:
            best_rmse = rmse
            best_pct = pct
    
    # Also evaluate uncalibrated raw blend
    raw_rmse = root_mean_squared_error(y_share, blend_share_raw)
    print(f"Weight NN: {w_nn:.2f} (GBDT: {w_gbdt:.2f}) | Prob AUC: {auc:.5f} | Raw RMSE: {raw_rmse:.5f} (Score: {1-raw_rmse:.5f}) | Best Gated ({best_pct}% zeros) RMSE: {best_rmse:.5f} (Score: {1-best_rmse:.5f})")
