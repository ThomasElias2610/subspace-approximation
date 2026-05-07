import numpy as np
import matplotlib.pyplot as plt
import time
from main import good_subspace

#plt.style.use('seaborn-whitegrid')
plt.style.use('default')
plt.rcParams.update({
    'font.size': 12,
    'axes.labelsize': 14,
    'axes.titlesize': 16,
    'legend.fontsize': 12,
})

def evaluate_2d_line_fit(eps, noise_sigma):
    np.random.seed(0)
    n = 200
    x = np.linspace(-5, 5, n)
    y = 2.0 * x + 1.0 + noise_sigma * np.random.randn(n)
    P2 = np.column_stack([x, y])
    mean_pt = P2.mean(axis=0)
    P2_centered = P2 - mean_pt

    true_dir = np.array([1.0, 2.0])
    true_dir /= np.linalg.norm(true_dir)

    start = time.time()
    F2 = good_subspace(np.eye(2), P2_centered, k=1, eps=eps)
    runtime = time.time() - start

    u = F2[:, 0]
    cos_angle = abs(np.dot(u, true_dir))
    angle_deg = np.degrees(np.arccos(np.clip(cos_angle, -1.0, 1.0)))

    proj_coords = (P2_centered @ u).reshape(-1, 1) * u.reshape(1, -1)
    P2_proj = proj_coords + mean_pt
    residuals = P2 - P2_proj
    l1_error = np.linalg.norm(residuals, axis=1).sum()

    return l1_error, runtime, angle_deg

if __name__ == "__main__":
    eps_values = [0.01, 0.05, 0.1, 0.5]
    noise = 0.5

    results = []
    for eps in eps_values:
        l1_err, runtime_secs, angle_err = evaluate_2d_line_fit(eps, noise)
        results.append((eps, l1_err, runtime_secs, angle_err))

    eps_arr = np.array([r[0] for r in results])
    l1_arr = np.array([r[1] for r in results])
    time_arr = np.array([r[2] for r in results])
    angle_arr = np.array([r[3] for r in results])

    # Plot L1 error & runtime vs ε
    fig, ax1 = plt.subplots(figsize=(8, 5))
    ax1.set_xlabel("ε value (log scale)")
    ax1.set_xscale('log')
    ax1.set_xticks(eps_arr)
    ax1.set_xticklabels(eps_arr)
    ax1.set_ylabel("L1 Error", color='tab:blue')
    ax1.plot(eps_arr, l1_arr, 'o-', color='tab:blue', label="L1 Error")
    ax1.tick_params(axis='y', labelcolor='tab:blue')

    ax2 = ax1.twinx()
    ax2.set_ylabel("Runtime (s)", color='tab:red')
    ax2.plot(eps_arr, time_arr, 's--', color='tab:red', label="Runtime")
    ax2.tick_params(axis='y', labelcolor='tab:red')

    plt.title(f"Parameter Sensitivity (Noise σ={noise})")
    fig.tight_layout()
    plt.savefig("param_sensitivity_eps_vs_error_runtime.png", dpi=300)
    plt.show()

    # Plot angle error vs ε
    fig2, ax = plt.subplots(figsize=(6, 5))
    ax.plot(eps_arr, angle_arr, 'd-', color='purple', label="Angle Error (°)")
    ax.set_xscale('log')
    ax.set_xticks(eps_arr)
    ax.set_xticklabels(eps_arr)
    ax.set_xlabel("ε value")
    ax.set_ylabel("Angle Error (degrees)")
    ax.set_title(f"ε vs Angle Error (Noise σ={noise})")
    ax.legend()
    plt.tight_layout()
    plt.savefig("param_sensitivity_eps_vs_angle.png", dpi=300)
    plt.show()
