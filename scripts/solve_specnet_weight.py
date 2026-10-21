import numpy as np

# Points (w_nn, MSE)
# w_nn = 0.0 -> RMSE = 0.227583374 -> MSE = 0.227583374^2
# w_nn = 0.3 -> RMSE = 0.222829724 -> MSE = 0.222829724^2
# w_nn = 0.5 -> RMSE = 0.223036554 -> MSE = 0.223036554^2

w = np.array([0.0, 0.30, 0.50])
rmse = np.array([0.227583374, 0.222829724, 0.223036554])
mse = rmse ** 2

# Fit parabola MSE(w) = A*w^2 + B*w + C
poly = np.polyfit(w, mse, 2)
A, B, C = poly

w_star = -B / (2 * A)
mse_star = np.polyval(poly, w_star)
rmse_star = np.sqrt(mse_star)
score_star = 1.0 - rmse_star

print(f"Parabola: MSE(w) = {A:.6f} * w^2 + {B:.6f} * w + {C:.6f}")
print(f"Optimal SpecNet Weight w*: {w_star:.4f} (i.e. {w_star*100:.1f}% SpecNet, {(1-w_star)*100:.1f}% GBDT)")
print(f"Theoretical Best RMSE at w*: {rmse_star:.6f}")
print(f"Theoretical Best Score at w*: {score_star:.6f}")

# Also let's check for linear RMSE parabola
poly_rmse = np.polyfit(w, rmse, 2)
A_r, B_r, C_r = poly_rmse
w_star_r = -B_r / (2 * A_r)
rmse_star_r = np.polyval(poly_rmse, w_star_r)
score_star_r = 1.0 - rmse_star_r

print(f"\nLinear RMSE Parabola: RMSE(w) = {A_r:.6f} * w^2 + {B_r:.6f} * w + {C_r:.6f}")
print(f"Optimal SpecNet Weight w* (RMSE): {w_star_r:.4f} (i.e. {w_star_r*100:.1f}% SpecNet, {(1-w_star_r)*100:.1f}% GBDT)")
print(f"Theoretical Best RMSE at w*: {rmse_star_r:.6f}")
print(f"Theoretical Best Score at w*: {score_star_r:.6f}")
