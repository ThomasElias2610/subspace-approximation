import numpy as np
import matplotlib.pyplot as plt
import time

from main import good_subspace

# Using a clean, publication style themw
plt.style.use('seaborn-v0_8-whitegrid')
plt.rcParams.update({
    'font.size': 12,
    'axes.labelsize': 14,
    'axes.titlesize': 16,
    'legend.fontsize': 12,
})

def evaluate_2d_line_fit(eps, noise_sigma):
    """
    1. Generate noisy points around y=2x+1.
    2. Center the data (Good-Subspace fits through origin).
    3. Fit k=1 using Good-Subspace.
    4. Return (L1 error, runtime, angle error).
    """
    np.random.seed(0)
    n = 200
    x = np.linspace(-5, 5, n)
    true_slope = 2.0
    true_intercept = 1.0
    noise = noise_sigma * np.random.randn(n)
    y = true_slope * x + true_intercept + noise
    P2 = np.column_stack([x, y])

    mean_pt = P2.mean(axis=0)
    P2_centered = P2 - mean_pt

    # True direction (unit) for error measurement
    true_dir = np.array([1.0, true_slope])
    true_dir /= np.linalg.norm(true_dir)

    start = time.time()
    F2 = good_subspace(np.eye(2), P2_centered, k=1, eps=eps)
    runtime = time.time() - start

    u = F2[:, 0]  # fitted unit direction
    cos_angle = abs(np.dot(u, true_dir))
    angle_deg = np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0)))

    # Compute L1 error: sum of Euclidean distances to the fitted line
    proj_coords = (P2_centered @ u).reshape(-1, 1) * u.reshape(1, -1)
    P2_proj = proj_coords + mean_pt
    residuals = P2 - P2_proj
    l1_error = np.linalg.norm(residuals, axis=1).sum()

    return l1_error, runtime, angle_deg

if __name__ == "__main__":
    # Example single run
    eps_example = 0.05
    noise_example = 0.5
    l1_err, runtime_secs, angle_err = evaluate_2d_line_fit(eps_example, noise_example)

    print(f"2D Fit Metrics (ε={eps_example}, σ={noise_example}):")
    print(f"  • L1 Error: {l1_err:.4f}")
    print(f"  • Runtime: {runtime_secs:.4f} seconds")
    print(f"  • Angle Error: {angle_err:.2f}°")

    # Re-generate for plotting
    np.random.seed(0)
    x = np.linspace(-5, 5, 200)
    y = 2.0 * x + 1.0 + noise_example * np.random.randn(200)
    P2 = np.column_stack([x, y])
    mean_pt = P2.mean(axis=0)
    P2_centered = P2 - mean_pt
    F2 = good_subspace(np.eye(2), P2_centered, k=1, eps=eps_example)
    u = F2[:, 0]
    line_pts = mean_pt + np.outer(np.array([-6, 6]), u)

    fig, ax = plt.subplots(figsize=(6, 6))
    ax.scatter(P2[:, 0], P2[:, 1],
               color='blue', alpha=0.6, label='Noisy Data')
    x_line = np.array([-6, 6])
    y_true = 2.0 * x_line + 1.0
    ax.plot(x_line, y_true, color='green', linewidth=2, label='True Line')
    ax.plot(line_pts[:, 0], line_pts[:, 1], color='red',
            linewidth=2, linestyle='--', label='Fitted (Good-Subspace)')
    textstr = (f"ε={eps_example}, σ={noise_example}\n"
               f"L1 Error={l1_err:.2f}\n"
               f"Angle Err={angle_err:.2f}°\n"
               f"Time={runtime_secs:.3f}s")
    ax.text(0.05, 0.95, textstr, transform=ax.transAxes, fontsize=12,
            verticalalignment='top',
            bbox=dict(boxstyle='round', facecolor='white', alpha=0.8))
    ax.set_title("2D Fit with Quantitative Metrics")
    ax.set_xlabel("x")
    ax.set_ylabel("y")
    ax.legend()
    ax.axis('equal')
    plt.tight_layout()
    plt.savefig("2D_line_fit_metrics.png", dpi=300)
    plt.show()
