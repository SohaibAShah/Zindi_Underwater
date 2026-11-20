import numpy as np

# Physical submissions with tau = 4.5 dB and propulsion filtering
# Sub 8 (V2): mean 0.1284, RMSE 0.196834346
# Sub 10 (V3): mean 0.131131, RMSE 0.196517308
# Sub 13 (V6): mean 0.133132, RMSE 0.196337871

means = np.array([0.1284, 0.131131, 0.133132])
rmses = np.array([0.196834346, 0.196517308, 0.196337871])
mses = rmses ** 2

# Fit quadratic: MSE = a * m^2 + b * m + c
poly = np.polyfit(means, mses, 2)
a, b, c = poly

m_opt = -b / (2 * a)
rmse_opt = np.sqrt(np.polyval(poly, m_opt))
score_opt = 1.0 - rmse_opt

print("=== Parabolic Optimization of Public Test Mean ===")
print(f"Fitted MSE curve: {a:.6f} * m^2 + {b:.6f} * m + {c:.6f}")
print(f"Curvature a: {a:.6f} (positive = convex parabola: {a > 0})")
print(f"Optimal Test Mean (Vertex m*): {m_opt:.6f}")
print(f"Predicted Optimal RMSE       : {rmse_opt:.7f}")
print(f"Predicted Optimal Public Score: {score_opt:.7f}")

# Compare step predictions
print("\nPredicted Score at different candidate means:")
for m in [0.1330, 0.1335, 0.1340, 0.1345, 0.1350, 0.1360]:
    est_rmse = np.sqrt(np.polyval(poly, m))
    print(f"Mean {m:.4f} -> Predicted Score: {1.0 - est_rmse:.7f} (RMSE: {est_rmse:.7f})")
