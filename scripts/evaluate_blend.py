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

print(f"Train samples: {len(y_share)}")
print(f"GBDT 3-Model Hurdle OOF RMSE: {root_mean_squared_error(y_share, oof_gbdt):.5f} | Score: {1.0 - root_mean_squared_error(y_share, oof_gbdt):.5f}")
print(f"SpecNet Deep Learning OOF RMSE: {root_mean_squared_error(y_share, oof_nn):.5f} | Score: {1.0 - root_mean_squared_error(y_share, oof_nn):.5f}")
print(f"GBDT Presence AUC: {roc_auc_score(y_score, prob_gbdt):.5f}")
print(f"SpecNet Presence AUC: {roc_auc_score(y_score, prob_nn):.5f}")

print("\n--- Linear Blend Search (GBDT + SpecNet) ---")
best_w = 1.0
best_rmse = 999.0
for w in np.linspace(0.0, 1.0, 21):
    blend = w * oof_gbdt + (1.0 - w) * oof_nn
    rmse = root_mean_squared_error(y_share, blend)
    if rmse < best_rmse:
        best_rmse = rmse
        best_w = w
    print(f"  GBDT {w:0.2f} + SpecNet {1.0-w:0.2f} -> RMSE: {rmse:.5f} | Score: {1.0 - rmse:.5f}")

print(f"\nBest OOF Blend: GBDT {best_w:0.2f} + SpecNet {1.0-best_w:0.2f} (RMSE: {best_rmse:.5f}, Score: {1.0 - best_rmse:.5f})")

# Evaluate Presence Blend
print("\n--- Presence Score Blend Search ---")
for w in np.linspace(0.0, 1.0, 11):
    blend_p = w * prob_gbdt + (1.0 - w) * prob_nn
    auc = roc_auc_score(y_score, blend_p)
    print(f"  GBDT prob {w:0.2f} + SpecNet prob {1.0-w:0.2f} -> AUC: {auc:.5f}")
