import sys
sys.path.insert(0, ".")
from pathlib import Path
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.metrics import root_mean_squared_error, roc_auc_score
from src.feats_vtuad import window_features

ROOT = Path(__file__).resolve().parents[1]

print("Loading Test and Synth datasets...")
test_df = pd.read_csv(ROOT / "data/raw/Test.csv")
ids = test_df["ID"].values
X_tst = test_df[[c for c in test_df.columns if c != "ID"]].to_numpy(dtype=np.float64).reshape(-1, 15, 25)

d = np.load(ROOT / "data/processed/synth/synth_s2.npz", allow_pickle=False)
N_tr = 40000
X_syn = d["X"][:N_tr].astype(np.float64)
y_syn = d["y"][:N_tr].astype(np.float64)
st_syn = d["station"][:N_tr]

F_tst = window_features(X_tst)
F_syn = window_features(X_syn)

# Select strictly invariant features (low-to-mid frequency propulsion and envelope features, no high-band raw peaks)
mean_syn = F_syn.mean()
std_syn = F_syn.std() + 1e-12
mean_tst = F_tst.mean()
shift_z = (mean_tst - mean_syn).abs() / std_syn

# Filter features: Shift Z <= 0.25 AND exclude any high band feature (b16 to b24)
bad_bands = [f"b{b:02d}" for b in range(16, 25)]
inv_cols = [c for c in F_syn.columns if shift_z[c] <= 0.28 and not any(b in c for b in bad_bands) and "high" not in c]

print(f"\nSelected {len(inv_cols)} strictly invariant features:")
print(inv_cols[:15])

# Train a Hurdle Classifier for vessel presence on invariant features
y_bin = (y_syn > 0).astype(int)

# 5-fold Leave-Station-Out CV
unique_st = np.unique(st_syn)
oof_clf = np.zeros(N_tr)
test_preds_clf = np.zeros(len(test_df))

oof_reg = np.zeros(N_tr)
test_preds_reg = np.zeros(len(test_df))

for st in unique_st:
    tr_m = st_syn != st
    va_m = st_syn == st
    
    # Classifier
    clf = lgb.LGBMClassifier(n_estimators=150, learning_rate=0.05, num_leaves=31, verbose=-1, random_state=42)
    clf.fit(F_syn.loc[tr_m, inv_cols], y_bin[tr_m])
    oof_clf[va_m] = clf.predict_proba(F_syn.loc[va_m, inv_cols])[:, 1]
    test_preds_clf += clf.predict_proba(F_tst[inv_cols])[:, 1] / len(unique_st)
    
    # Regressor on positives
    pos_tr = tr_m & (y_syn > 0)
    reg = lgb.LGBMRegressor(n_estimators=150, learning_rate=0.05, num_leaves=31, verbose=-1, random_state=42)
    reg.fit(F_syn.loc[pos_tr, inv_cols], y_syn[pos_tr])
    oof_reg[va_m] = reg.predict(F_syn.loc[va_m, inv_cols])
    test_preds_reg += reg.predict(F_tst[inv_cols]) / len(unique_st)

auc = roc_auc_score(y_bin, oof_clf)
print(f"\nOOF Leave-Station-Out Classification AUC: {auc:.5f}")

# Combined prediction
oof_final = np.where(oof_clf >= 0.35, np.clip(oof_reg, 0, 1), 0.0)
oof_score = 1.0 - root_mean_squared_error(y_syn, oof_final)
print(f"OOF Score (1 - RMSE): {oof_score:.5f}")
print(f"OOF Mean Prediction : {oof_final.mean():.4f} (True: {y_syn.mean():.4f})")
print(f"OOF Zero Percentage : {(oof_final == 0).mean() * 100:.1f}% (True: {(y_syn == 0).mean() * 100:.1f}%)")

# Test predictions
test_final = np.where(test_preds_clf >= 0.35, np.clip(test_preds_reg, 0, 1), 0.0)
print(f"\n--- TEST PREDICTIONS WITH INVARIANT FEATURES ---")
print(f"Test Mean Prediction: {test_final.mean():.4f}")
print(f"Test Zero Percentage: {(test_final == 0).mean() * 100:.1f}%")
print(f"Test Min: {test_final.min():.4f}, Max: {test_final.max():.4f}")

# Compare with Champion V3
v3 = pd.read_csv("submissions/sub_champion_v3_propulsion_optimal.csv")
s3 = v3["share_added_vessel"].values
print(f"Correlation with Champion V3: {np.corrcoef(test_final, s3)[0, 1]:.5f}")
