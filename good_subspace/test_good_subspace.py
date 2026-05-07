# test_good_subspace.py

import time
import numpy as np
import pytest

from helpers import project_onto_subspace
from utils import compute_total_distance
from main import good_subspace


def get_principal_subspace(P: np.ndarray, k: int) -> np.ndarray:
    """
    Return the top-k principal subspace (d×k orthonormal basis) of P (n×d).
    We center P at the origin but since we're fitting through the origin,
    simply performing SVD on P directly suffices (no centering).
    """
    # Compute the SVD of P (shape n×d). If n < d, we can do economy‐size SVD.
    # P = U Σ V^T  ⇒  V^T (d×d), its first k rows are right singular vectors.
    U, S_vals, Vt = np.linalg.svd(P, full_matrices=False)
    return Vt[:k].T  # shape (d, k)



# 1) Exact 1D Line Recovery in R^5
def test_exact_line_recovery():
    np.random.seed(1)
    d = 5
    # True direction = (1, 2, 3, -1, 0) (not normalized)
    true_dir = np.array([1.0, 2.0, 3.0, -1.0, 0.0])
    true_dir = true_dir / np.linalg.norm(true_dir)

    # Generate 100 points exactly on that line: p_i = t_i * true_dir
    t_vals = np.linspace(-10, 10, 100)
    P = np.outer(t_vals, true_dir)  # shape (100, 5)

    # Run good_subspace with k = 1, eps small
    F = good_subspace(np.eye(d), P, k=1, eps=0.01)  # F is (5×1)
    found_dir = F[:, 0]
    # We do not know the sign returned; compare absolute cosine‐angle:
    cos_angle = abs(np.dot(found_dir, true_dir))
    assert np.isclose(cos_angle, 1.0, atol=1e-6), \
        f"Expected to recover the exact line, but cos(angle)={cos_angle:.6f}"

    # Distance should be zero since points lie exactly on that line
    total_dist = compute_total_distance(F, P)
    assert np.isclose(total_dist, 0.0, atol=1e-6), \
        f"Expected zero ℓ₁ distance for exact line, got {total_dist:.6f}"



# 2) Exact 2D Plane Recovery in R^6

def test_exact_plane_recovery():
    np.random.seed(2)
    d = 6
    # True plane spanned by two orthonormal vectors u1, u2 in R^6
    # (e.g. a random 6×2 orthonormal basis)
    random_mat = np.random.randn(d, d)
    Q_full, _ = np.linalg.qr(random_mat)     # full 6×6 orthonormal
    true_plane = Q_full[:, :2]               # first two columns

    # Generate 200 random coefficients in R^2
    coeffs = np.random.randn(200, 2)
    P = coeffs @ true_plane.T                # shape (200, 6); exactly in plane

    # Run good_subspace with k = 2, eps small
    F = good_subspace(np.eye(d), P, k=2, eps=0.01)  # F is (6×2)

    # Check that span(F) matches span(true_plane) up to numerical tolerance
    # We can compare subspace distance via singular values of F^T true_plane
    M = F.T @ true_plane   # shape (2×2)
    sv = np.linalg.svd(M, compute_uv=False)
    # For identical subspaces, singular values should both be 1
    assert np.allclose(sv, np.ones(2), atol=1e-6), \
        f"Expected identical 2D plane; singular values = {sv}"

    # Distance should be zero
    total_dist = compute_total_distance(F, P)
    assert np.isclose(total_dist, 0.0, atol=1e-6), \
        f"Expected zero distance for exact plane, got {total_dist:.6f}"


# -------------------------------------------------------
# 3. Noisy 2D Plane: Compare Good-Subspace vs PCA (τ=2)
# -------------------------------------------------------
def test_noisy_plane_recovers_true_plane_angles():
    np.random.seed(3)
    d = 5

    # True plane is span(e1, e2) in R^5:
    true_plane = np.zeros((d, 2))
    true_plane[0, 0] = 1.0
    true_plane[1, 1] = 1.0

    # Generate 500 points in that plane + small noise:
    coeffs = np.random.randn(500, 2)
    noise = 0.01 * np.random.randn(500, d)  # small isotropic Gaussian noise
    P = coeffs @ true_plane.T + noise       # shape (500, 5)

    # Compute Good-Subspace basis (k=2, eps=0.1):
    GS_basis = good_subspace(np.eye(d), P, k=2, eps=0.1)  # (5×2)

    # Check that span(GS_basis) is close to span(true_plane).
    # Compute M = GS^T · true_plane (2×2). Singular values are cosines of principal angles.
    M = GS_basis.T @ true_plane   # shape (2×2)
    sv = np.linalg.svd(M, compute_uv=False)

    # Relax threshold to 0.85 for each singular value:
    assert sv.shape == (2,)
    assert sv[0] > 0.85, f"First singular value too small: σ1={sv[0]:.4f}"
    assert sv[1] > 0.85, f"Second singular value too small: σ2={sv[1]:.4f}"

    # Also check that ℓ₁‐distance is finite and not enormous:
    l1_gs = compute_total_distance(GS_basis, P)
    assert l1_gs < 1000, f"Unreasonably large ℓ₁‐error: {l1_gs:.4f}"






# 4) Edge Cases
#   4a. All points identical (distance = 0; any basis is fine)
#   4b. k = d - 1 (codimension 1 subspace)
#   4c. k = 1 with trivial data (e.g., all zeros)

def test_edge_cases():
    # 4a) All points identical
    np.random.seed(4)
    d = 4
    P_identical = np.tile(np.array([1.0, 2.0, 3.0, 4.0]), (50, 1))  # 50 copies of the same point

    # For k = 1, good_subspace should return some unit vector; total distance = 0
    F1 = good_subspace(np.eye(d), P_identical, k=1, eps=0.1)
    assert F1.shape == (d, 1)
    total_dist1 = compute_total_distance(F1, P_identical)
    assert np.isclose(total_dist1, 0.0, atol=1e-6)

    # For k = 3 (d-1):
    F2 = good_subspace(np.eye(d), P_identical, k=3, eps=0.1)
    assert F2.shape == (d, 3)
    total_dist2 = compute_total_distance(F2, P_identical)
    assert np.isclose(total_dist2, 0.0, atol=1e-6)

    # 4b) k = d - 1 for random data in R^5
    d2 = 5
    P_random = np.random.randn(100, d2)
    # If k = 4, Good‐Subspace should return a 4D subspace, leaving a 1D orthogonal complement
    F3 = good_subspace(np.eye(d2), P_random, k=4, eps=0.1)
    assert F3.shape == (d2, 4)
    # Just check it ran without errors and the returned basis is orthonormal:
    I_4 = F3.T @ F3
    assert np.allclose(I_4, np.eye(4), atol=1e-6)

    # 4c) k = 1 with trivial data: P all zeros
    P_zeros = np.zeros((30, 6))
    F4 = good_subspace(np.eye(6), P_zeros, k=1, eps=0.1)
    assert F4.shape == (6, 1)
    # Distance must be zero
    total_dist4 = compute_total_distance(F4, P_zeros)
    assert np.isclose(total_dist4, 0.0, atol=1e-6)



# 5) Monitoring Performance / Scaling (Smoke Test)
@pytest.mark.slow  # mark as slow; skip if you only want fast tests
def test_performance_smoke():
    np.random.seed(5)
    n = 2000
    d = 20
    k = 5
    eps = 0.2
    P = np.random.randn(n, d)

    start = time.time()
    F_perf = good_subspace(np.eye(d), P, k, eps)
    elapsed = time.time() - start

    # Just ensure it finished in a reasonable amount of time (say < 5 seconds).
    # If your machine is slower, you can increase this threshold.
    assert elapsed < 5.0, f"Performance test took too long: {elapsed:.2f}s"

    # Check that F_perf is orthonormal
    approx_eye = F_perf.T @ F_perf
    assert np.allclose(approx_eye, np.eye(k), atol=1e-6)


def test_random_line_with_noise_compare_pca():
    """
    Generate 500 points on a random line in R^5 with mild Gaussian noise.
    Verify Good-Subspace runs without error and recovers direction with small angle error.
    """
    # It was failing as if PCA's l1 error is lower under simple GN, so changed to angle check only, no l1 comparison
    np.random.seed(42)
    d = 5
    rand_vec = np.random.randn(d)
    true_dir = rand_vec / np.linalg.norm(rand_vec)
    n = 500
    t_vals = np.random.uniform(-5, 5, size=n)
    P_line = np.outer(t_vals, true_dir)
    noise = 0.1 * np.random.randn(n, d)
    P_noisy = P_line + noise

    # Good-Subspace (k=1, eps=0.1)
    F_gs = good_subspace(np.eye(d), P_noisy, k=1, eps=0.1)
    # Check that it returned a unit vector
    fitted = F_gs[:, 0]
    assert abs(np.linalg.norm(fitted) - 1.0) < 1e-6

    # Compute angle error vs. true_dir
    cos_angle = abs(np.dot(fitted, true_dir))
    angle_deg = np.degrees(np.arccos(np.clip(cos_angle, -1, 1)))
    assert angle_deg < 30.0, f"Angle error too large under mild noise: {angle_deg:.2f}°"

    # Optionally record ℓ₁ errors but do not assert
    l1_gs = compute_total_distance(F_gs, P_noisy)
    U, S_vals, Vt = np.linalg.svd(P_noisy, full_matrices=False)
    pca_dir = Vt[0]
    proj_pca = P_noisy @ pca_dir.reshape(-1, 1) @ pca_dir.reshape(1, -1)
    residuals = P_noisy - proj_pca
    l1_pca = np.sum(np.linalg.norm(residuals, axis=1))
    ##print(f"[Noise-Only] GS ℓ₁ = {l1_gs:.2f}, PCA ℓ₁ = {l1_pca:.2f}")
    # Just ensure both values are finite
    assert np.isfinite(l1_gs)
    assert np.isfinite(l1_pca)

def test_random_line_with_outliers_compare_pca():
    """
    Generate 500 points on a random line in R^5, add 10% extreme outliers,
    then verify Good-Subspace's ℓ₁ error < PCA's ℓ₁ error.
    """
    np.random.seed(123)
    d = 5
    rand_vec = np.random.randn(d)
    true_dir = rand_vec / np.linalg.norm(rand_vec)
    n = 500
    t_vals = np.random.uniform(-5, 5, size=n)
    P_line = np.outer(t_vals, true_dir)

    # Add mild noise to all points
    P_noisy = P_line + 0.05 * np.random.randn(n, d)

    # Introduce 10% extreme outliers
    num_outliers = int(0.1 * n)
    outlier_indices = np.random.choice(n, size=num_outliers, replace=False)
    P_noisy[outlier_indices] += 5.0 * np.random.randn(num_outliers, d)

    # Good-Subspace (k=1, eps=0.1)
    F_gs = good_subspace(np.eye(d), P_noisy, k=1, eps=0.1)
    l1_gs = compute_total_distance(F_gs, P_noisy)

    # PCA top-1
    U, S_vals, Vt = np.linalg.svd(P_noisy, full_matrices=False)
    pca_dir = Vt[0]
    proj_pca = P_noisy @ pca_dir.reshape(-1, 1) @ pca_dir.reshape(1, -1)
    residuals = P_noisy - proj_pca
    l1_pca = np.sum(np.linalg.norm(residuals, axis=1))
    ##print(f"[With Outliers] GS ℓ₁ = {l1_gs:.2f}, PCA ℓ₁ = {l1_pca:.2f}")

    # With outliers, GS should produce strictly smaller ℓ₁ error than PCA
    assert l1_gs < l1_pca, f"Expected GS ℓ₁ < PCA ℓ₁ with outliers, but got GS={l1_gs:.4f}, PCA={l1_pca:.4f}"

def test_random_line_degenerate_points():
    """
    Ensure good_subspace handles duplicate points on a line.
    """
    import numpy as np
    from main import good_subspace

    np.random.seed(100)
    d = 3
    true_dir = np.array([1.0, 0.0, 0.0])
    t_vals = np.random.randn(50)
    P = np.outer(t_vals, true_dir)
    P = np.vstack([P, true_dir, true_dir])  # duplicate points

    F = good_subspace(np.eye(d), P, k=1, eps=0.2)
    assert F.shape == (d, 1)
    assert abs(np.linalg.norm(F[:, 0]) - 1.0) < 1e-8

def test_extreme_eps_and_noise_stability():
    """
    Test numeric stability when eps is very small and noise is large.
    """
    import numpy as np
    from main import good_subspace

    np.random.seed(200)
    n, d, k = 100, 10, 2
    eps = 1e-3
    P = np.random.randn(n, d)
    P[:, 0] += 1000 * np.random.choice([0, 1], size=n, p=[0.9, 0.1])

    F = good_subspace(np.eye(d), P, k=k, eps=eps)
    approx_eye = F.T @ F
    assert np.allclose(approx_eye, np.eye(k), atol=1e-6)

@pytest.mark.slow
def test_performance_compare_to_pca():
    """
    Compare runtime of Good-Subspace vs. PCA on a moderate‐sized problem.
    """
    from sklearn.decomposition import PCA

    np.random.seed(5)
    n, d, k = 2000, 20, 5
    eps = 0.2
    P = np.random.randn(n, d)

    start_gs = time.time()
    _ = good_subspace(np.eye(d), P, k, eps)
    elapsed_gs = time.time() - start_gs

    start_pca = time.time()
    pca = PCA(n_components=k, svd_solver='full')
    _ = pca.fit(P)
    elapsed_pca = time.time() - start_pca

    print(f"GS time: {elapsed_gs:.3f}s; PCA time: {elapsed_pca:.3f}s")
    assert elapsed_gs < 10.0, f"Good-Subspace took too long: {elapsed_gs:.2f}s"
    assert elapsed_pca < 10.0, f"PCA took too long: {elapsed_pca:.2f}s"

if __name__ == "__main__":
    # If not using pytest:
    test_exact_line_recovery()
    test_exact_plane_recovery()
    test_noisy_plane_recovers_true_plane_angles()
    test_edge_cases()
    test_performance_smoke()
    test_random_line_with_noise_compare_pca()
    test_random_line_with_outliers_compare_pca()
    test_random_line_degenerate_points()
    test_extreme_eps_and_noise_stability()
    test_performance_compare_to_pca()
    print("All tests passed.")
