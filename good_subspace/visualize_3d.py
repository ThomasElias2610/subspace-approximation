# visualize_3d.py

import numpy as np
import matplotlib.pyplot as plt
from mpl_toolkits.mplot3d import Axes3D

# Run this from the folder containing main.py
from main import good_subspace

# Generate synthetic 3D data around a true plane z = 0.5x + 1.5y + 2, with noise
np.random.seed(1)
n_points_3d = 500
X = np.random.uniform(-5, 5, size=n_points_3d)
Y = np.random.uniform(-5, 5, size=n_points_3d)
Z = 0.5 * X + 1.5 * Y + 2 + np.random.normal(scale=0.5, size=n_points_3d)
P3 = np.column_stack([X, Y, Z])  # shape (500, 3)

#Center data
mean3 = P3.mean(axis=0)
P3_centered = P3 - mean3

# Fit k=2 plane using Good-Subspace (ε = 0.05)
F3 = good_subspace(np.eye(3), P3_centered, k=2, eps=0.05)  # (3×2)

# Compute the fitted plane’s normal vector
u1 = F3[:, 0]
u2 = F3[:, 1]
plane_normal = np.cross(u1, u2)  # shape (3,)

#  Create a grid of (x,y) to plot the fitted plane
grid_x = np.linspace(-6, 6, 30)
grid_y = np.linspace(-6, 6, 30)
xx, yy = np.meshgrid(grid_x, grid_y)
# The plane satisfies normal · (X, Y, Z) = normal · (mean3)
d_val = plane_normal @ mean3
zz = (d_val - plane_normal[0]*xx - plane_normal[1]*yy) / plane_normal[2]

# Plotting
fig = plt.figure(figsize=(8, 6))
ax = fig.add_subplot(111, projection='3d')

# Scatter the noisy points
ax.scatter(P3[:, 0], P3[:, 1], P3[:, 2],
           color='blue', alpha=0.4, label='Noisy Data')

# Plot the fitted plane as a semi-transparent surface
ax.plot_surface(xx, yy, zz, color='red', alpha=0.5, rstride=1, cstride=1)

# Plot some hints of the true plane:
# true_plane_z = 0.5*xx + 1.5*yy + 2
# ax.plot_wireframe(xx, yy, true_plane_z, color='green', alpha=0.3, rstride=5, cstride=5)

ax.set_title("3D: Noisy Data & Fitted Plane (Good-Subspace)")
ax.set_xlabel("X")
ax.set_ylabel("Y")
ax.set_zlabel("Z")
ax.legend()
plt.savefig("3D: Noisy Data & Fitted Plane.png", dpi=300)
plt.show()
