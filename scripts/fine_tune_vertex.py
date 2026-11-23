import numpy as np

# Points with very close alpha (0.50 to 0.65):
# V3: m = 0.131131, RMSE = 0.196517308
# V6: m = 0.133132, RMSE = 0.196337871
# V8: m = 0.134708, RMSE = 0.196358726

means = np.array([0.131131, 0.133132, 0.134708])
rmses = np.array([0.196517308, 0.196337871, 0.196358726])
mses = rmses ** 2

poly = np.polyfit(means, mses, 2)
a, b, c = poly
m_opt = -b / (2 * a)
rmse_opt = np.sqrt(np.polyval(poly, m_opt))
score_opt = 1.0 - rmse_opt

print("=== PARABOLIC VERTEX FROM (V3, V6, V8) ===")
print(f"a: {a:.6f}, b: {b:.6f}, c: {c:.6f}")
print(f"Exact Vertex m*: {m_opt:.6f}")
print(f"Optimal Expected RMSE: {rmse_opt:.7f}")
print(f"Optimal Expected Score: {score_opt:.7f}")
