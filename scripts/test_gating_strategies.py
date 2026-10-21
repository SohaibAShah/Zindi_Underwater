import numpy as np
import pandas as pd
from sklearn.metrics import root_mean_squared_error

df_train = pd.read_csv("data/raw/Train.csv")
y_share = df_train["share_added_vessel"].values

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

print(f"y_share mean: {np.mean(y_share):.5f}, true zeros: {np.mean(y_share==0)*100:.1f}%")

# Let's compare Sub 6 methodology on OOF:
# Sub 6: gate GBDT at 32%, gate NN at 32%, blend 70/30, then re-scale mean.
th_gbdt = np.percentile(prob_gbdt, 32)
gbdt_gated = np.where(prob_gbdt > th_gbdt, oof_gbdt, 0.0)
gbdt_cal = gbdt_gated * (np.mean(y_share) / np.mean(gbdt_gated))

th_nn = np.percentile(prob_nn, 32)
nn_gated = np.where(prob_nn > th_nn, oof_nn, 0.0)
nn_cal = nn_gated * (np.mean(y_share) / np.mean(nn_gated))

sub6_style_oof = 0.70 * gbdt_cal + 0.30 * nn_cal
sub6_style_oof = sub6_style_oof * (np.mean(y_share) / np.mean(sub6_style_oof))
print(f"Sub 6 style on OOF: RMSE = {root_mean_squared_error(y_share, sub6_style_oof):.5f}, zeros = {np.mean(sub6_style_oof==0)*100:.1f}%")

# What about 50/50 blend in Sub 6 style?
blend_50_50_style = 0.50 * gbdt_cal + 0.50 * nn_cal
blend_50_50_style = blend_50_50_style * (np.mean(y_share) / np.mean(blend_50_50_style))
print(f"50/50 blend (Sub 6 style): RMSE = {root_mean_squared_error(y_share, blend_50_50_style):.5f}, zeros = {np.mean(blend_50_50_style==0)*100:.1f}%")

# What about 30/70 blend in Sub 6 style?
blend_30_70_style = 0.30 * gbdt_cal + 0.70 * nn_cal
blend_30_70_style = blend_30_70_style * (np.mean(y_share) / np.mean(blend_30_70_style))
print(f"30/70 blend (Sub 6 style): RMSE = {root_mean_squared_error(y_share, blend_30_70_style):.5f}, zeros = {np.mean(blend_30_70_style==0)*100:.1f}%")

# What if we gate AFTER blending? (Unified gating)
prob_blend = 0.50 * prob_gbdt + 0.50 * prob_nn
for pct in [15, 20, 25, 30, 32, 35]:
    th = np.percentile(prob_blend, pct)
    raw_blend = 0.50 * oof_gbdt + 0.50 * oof_nn
    gated = np.where(prob_blend > th, raw_blend, 0.0)
    gated = gated * (np.mean(y_share) / np.mean(gated))
    print(f"50/50 with post-blend gating at {pct}% zeros: RMSE = {root_mean_squared_error(y_share, gated):.5f}")

for pct in [15, 20, 25, 30, 32, 35]:
    th = np.percentile(prob_blend, pct)
    raw_blend = 0.30 * oof_gbdt + 0.70 * oof_nn
    gated = np.where(prob_blend > th, raw_blend, 0.0)
    gated = gated * (np.mean(y_share) / np.mean(gated))
    print(f"30/70 with post-blend gating at {pct}% zeros: RMSE = {root_mean_squared_error(y_share, gated):.5f}")
