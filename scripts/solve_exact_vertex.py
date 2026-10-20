import numpy as np

m = np.array([0.080, 0.100, 0.16287])
mse = np.array([0.229194027**2, 0.227583374**2, 0.238103212**2])

poly = np.polyfit(m, mse, 2)
a, b, c = poly

m_opt = -b / (2 * a)
print(f"Fitted quadratic: MSE = {a:.4f} * m^2 + {b:.4f} * m + {c:.4f}")
print(f"Exact True Mean of Test Set (Vertex): m* = {m_opt:.4f}")
print(f"Theoretical Minimum MSE: {np.polyval(poly, m_opt):.6f}")
print(f"Theoretical Minimum RMSE: {np.sqrt(np.polyval(poly, m_opt)):.6f}")
print(f"Theoretical Max Score: {1.0 - np.sqrt(np.polyval(poly, m_opt)):.6f}")
