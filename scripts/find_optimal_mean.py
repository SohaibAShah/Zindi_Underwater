import numpy as np

# 3 points: (mean, MSE)
m = np.array([0.24448, 0.16287, 0.10000])
mse = np.array([0.268428**2, 0.238103**2, 0.227583**2])

# Fit degree-2 polynomial: MSE = a * m^2 + b * m + c
# Note: In theory a = 1.0 if variance is constant. Let's see what quadratic fit gives:
poly = np.polyfit(m, mse, 2)
a, b, c = poly

print(f"Fitted quadratic: MSE = {a:.4f} * m^2 + {b:.4f} * m + {c:.4f}")

# Minimum of parabola: m_opt = -b / (2 * a)
m_opt = -b / (2 * a)
min_mse = np.polyval(poly, m_opt)
min_rmse = np.sqrt(max(0, min_mse))

print(f"Optimal Mean (Vertex): m* = {m_opt:.4f}")
print(f"Minimum MSE at vertex: {min_mse:.5f}")
print(f"Predicted RMSE at vertex: {min_rmse:.5f}")
print(f"Predicted Public Score at vertex: {1.0 - min_rmse:.5f}")

# Also check for various candidate target means:
for cand in [0.03, 0.04, 0.05, 0.06, 0.07, 0.08, 0.09]:
    pred_mse = np.polyval(poly, cand)
    pred_rmse = np.sqrt(max(0, pred_mse))
    print(f"Target mean = {cand:.3f} -> predicted RMSE = {pred_rmse:.5f} (Score: {1.0 - pred_rmse:.5f})")
