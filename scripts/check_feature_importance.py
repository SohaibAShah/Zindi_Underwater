import sys
sys.path.insert(0, ".")
import numpy as np
import pandas as pd
import lightgbm as lgb
from sklearn.model_selection import KFold
from src.features import prepare_datasets

train = pd.read_csv("data/raw/Train.csv")
y_share = train["share_added_vessel"]
y_binary = ((train["score_added_vessel"] > 0.5) | (y_share > 0.001)).astype(int)

train_feat = prepare_datasets(train)
drop_cols = ["ID", "share_added_vessel", "score_added_vessel"]
feature_cols = [c for c in train_feat.columns if c not in drop_cols]
X = train_feat[feature_cols]

clf = lgb.LGBMClassifier(n_estimators=300, learning_rate=0.05, verbose=-1, random_state=42)
clf.fit(X, y_binary)

importances = pd.Series(clf.feature_importances_, index=feature_cols).sort_values(ascending=False)
print("Top 25 most important features for Stage 1 Classifier:")
print(importances.head(25))
