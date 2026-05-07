# test_helpers.py

import numpy as np
import pytest
from helpers import generate_random_lines, sample_weighted, orth_complement_line, project_onto_subspace


np.random.seed(0)  # for reproducibility

def test_weights_are_l1_in_subspace():
    # Create a simple 2D subspace: S_basis spans the first two coordinates of R^3
    S_basis = np.array([
        [1.0, 0.0],
        [0.0, 1.0],
        [0.0, 0.0]
    ])  # shape (3,2)

    # P: four points in R^3
    P = np.array([
        [2.0, 0.0, 5.0],   # subspace‐coords = [2,0] -> ℓ₁ = 2
        [0.0, 3.0, -1.0],  # subspace‐coords = [0,3] -> ℓ₁ = 3
        [1.0, 1.0, 0.0],   # subspace‐coords = [1,1] -> ℓ₁ = 2
        [0.0, 0.0, 4.0],   # subspace‐coords = [0,0] -> ℓ₁ = 0
    ])

    # Manually compute weights:
    coords_all = P @ S_basis          # (4×2): [[2,0],[0,3],[1,1],[0,0]]
    expected_weights = np.sum(np.abs(coords_all), axis=1)  # [2, 3, 2, 0]

    # Now call generate_random_lines (once, just to fetch weights internally).
    # We only care that no error is thrown and sample_weighted would draw
    # proportionally if invoked. We'll test sample_weighted directly:
    w = expected_weights.copy()
    # Force 10000 draws to see empirical distribution ~ weights / sum(weights)
    counts = np.zeros(4, dtype=int)
    for _ in range(10000):
        idx = sample_weighted(P, w)
        counts[idx] += 1
    # Normalize counts to approximate probabilities
    probs = counts / counts.sum()
    # Theoretical probabilities = w / sum(w) = [2/7, 3/7, 2/7, 0]
    expected_probs = expected_weights / expected_weights.sum()

    # Check that each nonzero weight index is close to expected probability
    for i in range(3):
        assert abs(probs[i] - expected_probs[i]) < 0.02

    # Index 3 has weight zero → should never be chosen
    assert probs[3] < 1e-3


def test_generate_lines_returns_unit_vectors_in_subspace_coords():
    # Let S_basis = identity in R^3 (so subspace = entire R^3, m = 3)
    S_basis = np.eye(3)
    # Make P lie exactly on the line x=y=z (so the best “line” is that direction)
    t = np.linspace(-5, 5, 11)
    P = np.stack([t, t, t], axis=1)  # shape (11,3)

    lines = generate_random_lines(P, S_basis, eps=0.5)
    # Each returned "coord_u" should be unit‐length (ℓ₂) in R³
    for coord in lines:
        norm = np.linalg.norm(coord)
        assert abs(norm - 1.0) < 1e-8

        # Because every point in P lies on [1,1,1]/√3, the candidates v_p and v_q
        # computed in ambient will both be ±(1,1,1)/√3. After mixing and re-normalizing,
        # u must still lie on that same line. So coord should be ±(1,1,1)/√3 exactly
        # (up to sign).  Check dot‐product to confirm:
        ideal = np.array([1.0, 1.0, 1.0]) / np.sqrt(3.0)
        dot = abs(np.dot(coord, ideal))
        assert abs(dot - 1.0) < 1e-8


def test_generate_lines_on_2d_plane():
    # Let S_basis span the first two coordinates of R^3 (a 2D plane)
    S_basis = np.array([[1.0, 0.0],
                        [0.0, 1.0],
                        [0.0, 0.0]])
    # Construct three points that lie on the xy‐plane:
    P = np.array([
        [1.0, 0.0, 5.0],   # in plane: (1,0)
        [0.0, 2.0, -3.0],  # in plane: (0,2)
        [-1.0, 1.0, 4.0],  # in plane: (-1,1)
        [ 0.5, 0.5, 0.0]   # in plane: (0.5,0.5)
    ])
    # We only care that returned coords lie in ℝ² (the subspace coords),
    # and after mapping S_basis @ coord → gets an ambient 3‐vector in the plane.
    lines = generate_random_lines(P, S_basis, eps=0.5)

    for coord in lines:
        # coord should be a unit‐vector in R²
        assert coord.shape == (2,)
        assert abs(np.linalg.norm(coord) - 1.0) < 1e-8

        # Map back to ambient: u_ambient = S_basis @ coord
        u_ambient = S_basis @ coord  # shape (3,)
        # Check that the z‐component is zero (i.e. lies in the plane x‐y)
        assert abs(u_ambient[2]) < 1e-8

        # Also verify u_ambient has unit length
        assert abs(np.linalg.norm(u_ambient) - 1.0) < 1e-8


def test_generate_random_lines_invalid_eps():
    # eps must be strictly between 0 and 1
    P = np.random.randn(4, 3)
    S_basis = np.eye(3)
    with pytest.raises(ValueError):
        generate_random_lines(P, S_basis, eps=0.0)
    with pytest.raises(ValueError):
        generate_random_lines(P, S_basis, eps=1.0)

def test_orth_complement_line_nonunit():
    # u_coords must be unit length
    S_basis = np.eye(3)
    with pytest.raises(ValueError):
        orth_complement_line(np.array([1.0, 1.0]), S_basis)  # norm != 1

def test_project_onto_subspace_invalid_basis():
    # basis columns must be orthonormal
    from helpers import project_onto_subspace
    P = np.random.randn(5, 2)
    bad_basis = np.array([[1.0, 1.0],
                          [0.0, 0.0]])
    with pytest.raises(ValueError):
        project_onto_subspace(P, bad_basis)

if __name__ == "__main__": #wihtout pytest
    test_weights_are_l1_in_subspace()
    test_generate_lines_returns_unit_vectors_in_subspace_coords()
    test_generate_lines_on_2d_plane()
    test_generate_random_lines_invalid_eps()
    test_orth_complement_line_nonunit()
    test_project_onto_subspace_invalid_basis()
    print("All helper sampling tests passed.")
