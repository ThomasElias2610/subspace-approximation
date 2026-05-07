# helpers.py
import numpy as np
from scipy.linalg import null_space


# weighted sampling 
def sample_weighted(P: np.ndarray, weights: np.ndarray) -> int:
    # Return an index i ∈ {0,…,n−1} with probability a weights[i].
    w = np.asarray(weights, dtype=float)
    if (w < 0).any():
        raise ValueError("weights must be non-negative")
    total = w.sum()
    if total == 0:
        raise ValueError("all weights are zero")
    return np.random.choice(len(P), p=w / total)


# random candidate lines
def generate_random_lines(P: np.ndarray,
                          S_basis: np.ndarray,
                          eps: float) -> list[np.ndarray]:
    # Sampling Θ((1/ε)·log(1/ε)) random unit‐vectors (lines) inside span(S_basis),exactly as described in Shyamalkumar & Varadarajan
    
    # Validate eps: must satisfy 0 < eps < 1. Otherwise T = ceil((1/eps)*log(1/eps)) breaks.
    if not (0.0 < eps < 1.0):
        raise ValueError(f"generate_random_lines: eps must be in (0,1), got {eps}")
    # Number of samples T = Θ((1/ε)·log(1/ε)), but T is at least 1
    T = int(np.ceil((1.0 / eps) * np.log(1.0 / eps)))
    lines: list[np.ndarray] = []
    if T < 1:
        T = 1

    # Compute ℓ₁‐weights within subspace S:
    #    coords_all is shape (n, m), where m = S_basis.shape[1].
    #    Each row coords_all[i] = S_basis^T @ P[i] are the coordinates of p_i in S.
    coords_all = P @ S_basis         # (n × m) because S_basis is (d × m), P is (n × d)
    weights = np.sum(np.abs(coords_all), axis=1)  # weight_i = ∥coords_all[i]∥₁
    
    # Case check
    if np.allclose(weights, 0.0):
        m = S_basis.shape[1]
        fallback = np.zeros(m, dtype=float)
        fallback[0] = 1.0
        return [fallback]

    n, d = P.shape
    m = S_basis.shape[1]

    for _ in range(T):
        # Pick two points p and q (indices i,j) with prob proportional to weights
        i = sample_weighted(P, weights)
        j = sample_weighted(P, weights)

        # Project p and q into S and normalize to get v_p, v_q in ℝᵈ:
        coords_p = coords_all[i]             # shape (m,)
        norm_p = np.linalg.norm(coords_p)    # ℓ₂‐norm of coords_p
        if norm_p == 0:
            # This means P[i] projects to the origin in S. Skip this iteration.
            continue
        v_p = (S_basis @ coords_p) / norm_p  # unit‐vector in ℝᵈ

        coords_q = coords_all[j]
        norm_q = np.linalg.norm(coords_q)
        if norm_q == 0:
            # Skip if q projects to origin as well.
            continue
        v_q = (S_basis @ coords_q) / norm_q  # unit‐vector in ℝᵈ

        # Mix uniformly along the segment [v_p -> v_q]:
        alpha = np.random.rand()  # Uniform in [0,1]
        u_hat = (1.0 - alpha) * v_p + alpha * v_q
        norm_u_hat = np.linalg.norm(u_hat)
        if norm_u_hat == 0:
            # If v_p = -v_q exactly, u_hat might be zero; skip this iteration.
            continue
        u = u_hat / norm_u_hat     # Now u is a unit‐vector in R^d, lying in S

        # Convert u back to coordinates in S:
        coord_u = S_basis.T @ u    # shape (m,)
        # Because u is in the span of S_basis, ∥coord_u∥₂ should be 1 (up to numerical error).
        # To be safe, renormalize numerically:
        coord_u_norm = np.linalg.norm(coord_u)
        if coord_u_norm == 0:
            # Should not happen, but just in case so:
            continue
        coord_u = coord_u / coord_u_norm  # makes it exactly unit in m‐dim

        #  Append this as one candidate “line” (in subspace coordinates).
        lines.append(coord_u)

    # Fallback: ensure we return at least one line
    if not lines:
        # Simply take the first column of S_basis (it’s already unit‐length in S)
        fallback = np.zeros(m, dtype=float)
        fallback[0] = 1.0
        lines.append(fallback)

    return lines


# orthogonal complement of a line
def orth_complement_line(u_coords: np.ndarray,
                         S_basis: np.ndarray) -> np.ndarray:

    # Validate: u_coords must be (approximately) unit length before computing null_space.
    norm_u = np.linalg.norm(u_coords)
    if not np.isclose(norm_u, 1.0, atol=1e-8):
        raise ValueError(f"orth_complement_line: u_coords must be unit length, got norm={norm_u:.8f}")
    # 1. We assume u_coords is a unit‐vector in R^m (subspace coords).
    α = u_coords   # shape (m,)

    # 2. Find an (m * (m−1)) orthonormal basis of the hyperplane α^T x = 0 in R^m
    Q_sub_coords = null_space(α.reshape(1, -1))  # shape (m, m−1)

    # 3. Map those m‐vectors back to ambient coordinates via S_basis
    S_prime_basis = S_basis @ Q_sub_coords       # shape (d, m−1)

    return S_prime_basis

                 


# projection routine
def project_onto_subspace(P: np.ndarray,
                          basis: np.ndarray) -> np.ndarray:
    # Orthogonally project each point (rows of P) onto span(basis), basis must have orthonormal columns (which we maintain everywhere).

    # Validate: basis must have orthonormal columns (basis^T basis = I).
    mat = basis.T @ basis
    if not np.allclose(mat, np.eye(mat.shape[0]), atol=1e-6):
        raise ValueError("project_onto_subspace: input `basis` columns must be orthonormal.")

    proj_mat = basis @ basis.T             # d*d projection matrix
    return (proj_mat @ P.T).T              # keep (n*d) shape
