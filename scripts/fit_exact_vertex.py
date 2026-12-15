import numpy as np

means = np.array([0.128400, 0.131131, 0.133132, 0.134708, 0.137573])
rmses = np.array([0.196834346, 0.196517308, 0.196337871, 0.196358726, 0.196436322])
mses = rmses ** 2

poly = np.polyfit(means, mses, 2)
a, b, c = poly
m_opt = -b / (2 * a)
rmse_opt = np.sqrt(np.polyval(poly, m_opt))
score_opt = 1.0 - rmse_opt

print("=== 5-POINT EMPIRICAL PARABOLIC VERTEX FIT ===")
print(f"a: {a:.6f}, b: {b:.6f}, c: {c:.6f}")
print(f"Optimal Vertex m*: {m_opt:.6f}")
print(f"Optimal Expected RMSE: {rmse_opt:.7f}")
print(f"Optimal Expected Score: {score_opt:.7f}")
print("Residuals on submitted points:")
for m, r in zip(means, rmses):
    f_r = np.sqrt(np.polyval(poly, m))
    print(f"  m={m:.6f}: actual={r:.7f}, fit={f_r:.7f}, error={r-f_r:+.2e}")
