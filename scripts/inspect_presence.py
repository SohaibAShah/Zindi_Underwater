import numpy as np
import pandas as pd

train = pd.read_csv("data/raw/Train.csv")
test = pd.read_csv("data/raw/Test.csv")

y_share = train["share_added_vessel"].values
y_binary = (y_share > 0).astype(int)

# Let's see what features correlate with y_binary on train
features = [c for c in train.columns if c not in ["ID", "share_added_vessel", "score_added_vessel"]]

corrs = []
for f in features:
    c = np.corrcoef(train[f].values, y_binary)[0, 1]
    corrs.append((f, c))

corrs.sort(key=lambda x: abs(x[1]), reverse=True)
print("Top 10 correlated features with vessel presence in Train:")
for f, c in corrs[:10]:
    print(f"  {f}: {c:.4f}")

# Now let's inspect what our GBDT hurdle and NN predicted on test for presence
prob_gbdt = np.load("oof/test_score_lgb.npy")
prob_nn = np.load("oof/test_prob_nn.npy")

print("\nTest presence predictions:")
print(f"  GBDT test prob mean: {np.mean(prob_gbdt):.4f}, min: {np.min(prob_gbdt):.4f}, max: {np.max(prob_gbdt):.4f}")
print(f"  SpecNet test prob mean: {np.mean(prob_nn):.4f}, min: {np.min(prob_nn):.4f}, max: {np.max(prob_nn):.4f}")

# Let's check how presence was trained in GBDT
# In train_hurdle.py, what was the binary target?
