import numpy as np
import pandas as pd
from sklearn.model_selection import KFold
import lightgbm as lgb
from sklearn.metrics import mean_squared_error, roc_auc_score

df = pd.read_csv("data/raw/Train.csv")
print("Loaded Train.csv:", df.shape)
y_share = df["share_added_vessel"].values
y_binary = (df["score_added_vessel"].values > 0.5).astype(int)

# Use basic acoustic features
cols = [c for c in df.columns if c not in ["ID", "share_added_vessel", "score_added_vessel"]]
X = df[cols]

kf = KFold(n_splits=5, shuffle=True, random_state=42)

# Test 1: Single regressor
oof_single = np.zeros(len(df))
for tr, va in kf.split(X, y_share):
    m = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.05, verbose=-1, random_state=42, n_jobs=2)
    m.fit(X.iloc[tr], y_share[tr])
    oof_single[va] = np.clip(m.predict(X.iloc[va]), 0, 1)

rmse_single = np.sqrt(mean_squared_error(y_share, oof_single))
score_single = 1.0 - rmse_single
print(f"Single Regressor: RMSE = {rmse_single:.5f} | Score (1-RMSE) = {score_single:.5f}")

# Test 2: Two-Stage Hurdle (Stage 1 Classifier + Stage 2 Regressor on positives)
oof_prob = np.zeros(len(df))
oof_cond = np.zeros(len(df))

for tr, va in kf.split(X, y_share):
    # Stage 1: Classifier
    clf = lgb.LGBMClassifier(n_estimators=200, learning_rate=0.05, verbose=-1, random_state=42, n_jobs=2)
    clf.fit(X.iloc[tr], y_binary[tr])
    oof_prob[va] = clf.predict_proba(X.iloc[va])[:, 1]
    
    # Stage 2: Regressor on positives
    tr_pos = tr[y_share[tr] > 0]
    reg = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.05, verbose=-1, random_state=42, n_jobs=2)
    reg.fit(X.iloc[tr_pos], y_share[tr_pos])
    oof_cond[va] = np.clip(reg.predict(X.iloc[va]), 0, 1)

auc_s1 = roc_auc_score(y_binary, oof_prob)
oof_hurdle = oof_prob * oof_cond
rmse_hurdle = np.sqrt(mean_squared_error(y_share, oof_hurdle))
score_hurdle = 1.0 - rmse_hurdle
print(f"Stage 1 Classifier ROC-AUC: {auc_s1:.5f}")
print(f"Two-Stage Hurdle (P * S_cond): RMSE = {rmse_hurdle:.5f} | Score (1-RMSE) = {score_hurdle:.5f}")

# Test 3: Regressor trained on all data, combined with thresholding or gating
oof_all = np.zeros(len(df))
for tr, va in kf.split(X, y_share):
    reg_all = lgb.LGBMRegressor(n_estimators=200, learning_rate=0.05, verbose=-1, random_state=42, n_jobs=2)
    reg_all.fit(X.iloc[tr], y_share[tr])
    oof_all[va] = np.clip(reg_all.predict(X.iloc[va]), 0, 1)

for thresh in [0.2, 0.3, 0.4, 0.5]:
    gated = np.where(oof_prob > thresh, oof_all, 0.0)
    rmse_gated = np.sqrt(mean_squared_error(y_share, gated))
    print(f"Hard Gating (thresh={thresh:.1f}): RMSE = {rmse_gated:.5f} | Score (1-RMSE) = {1.0 - rmse_gated:.5f}")

# Thresholding on conditional
for thresh in [0.15, 0.25, 0.35, 0.5]:
    hurdle_thresh = np.where(oof_prob > thresh, oof_prob * oof_cond, 0.0)
    rmse_ht = np.sqrt(mean_squared_error(y_share, hurdle_thresh))
    print(f"Hurdle + Threshold (thresh={thresh:.2f}): RMSE = {rmse_ht:.5f} | Score (1-RMSE) = {1.0 - rmse_ht:.5f}")
