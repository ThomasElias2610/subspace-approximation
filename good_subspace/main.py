import numpy as np
from helpers import (
    generate_random_lines,
    orth_complement_line,
    project_onto_subspace,
)
from utils import compute_total_distance



def good_subspace(S_basis: np.ndarray,
                  P: np.ndarray,
                  k: int,
                  eps: float) -> np.ndarray:
    d, m = S_basis.shape
    assert 1 <= k <= m, "k must satisfy 1 ≤ k ≤ dim(S)"


    if k == 1:

    # Shyamalkumar and Varadarajan (Section 3, Lemma 3.1):
    # “Pick two points independently with prob proportional L1, project to S,
    # pick a random point on the segment, normalize, repeat T times,
    # then return one candidate uniformly at random.”

        # Generate Θ((1/ε)·log(1/ε)) candidate lines in subspace coords (size m each)
        lines = generate_random_lines(P, S_basis, eps)

        # Pick one uniformly at random
        idx = np.random.randint(len(lines))
        u_coords = lines[idx] # shape (m,)

        # Convert that to ambient‐unit vector (d,)
        u_ambient = S_basis @ u_coords         # already unit length in R^d

        # Return as a (d × 1) basis
        return u_ambient.reshape(-1, 1)

    # Recursive case: k > 1
    # Generate candidate lines (as m‐vector coords in S)
    lines = generate_random_lines(P, S_basis, eps)
    idx = np.random.randint(len(lines))
    u_coords = lines[idx]                    # shape (m,)

    # Convert chosen line into ambient
    u_ambient = S_basis @ u_coords           # shape (d,)

    # Compute S' = S ∩ (u_ambient)^⊥ via subspace coords
    S_prime = orth_complement_line(u_coords, S_basis)
    #    → S_prime is (d × (m−1)), orthonormal columns in R^d.

    # Project all points onto S' (still ambient shape (n,d))
    P_prime = project_onto_subspace(P, S_prime)

    # Recurse: find a (k−1)-flat inside S'. Returns an ambient (d × (k−1)) basis.
    G_sub = good_subspace(S_prime, P_prime, k - 1, eps)
    #G_sub is (d * (k−1)), each column lying in span(S_prime) ⊆ R^d.

    # Stack the chosen line (u_ambient) with the recursive basis G_sub
    U = np.column_stack([u_ambient.reshape(-1, 1), G_sub])  # shape (d, k)

    # Re‐orthonormalize via QR
    Q, _ = np.linalg.qr(U)     # Q is (d * k) with orthonormal columns

    return Q


def main():
    import argparse
    parser = argparse.ArgumentParser(
        description="Good‐Subspace: approximate k‐flat fitting"
    )
    parser.add_argument("input_csv", help="CSV of n points (rows) in d dimensions")
    parser.add_argument("k", type=int, help="Target subspace dimension")
    parser.add_argument("--eps", type=float, default=0.1,
                        help="Approximation parameter ε (default 0.1)")
    args = parser.parse_args()

    # Load data
    P = np.loadtxt(args.input_csv, delimiter=",")  # shape (n, d)
    n, d = P.shape

    # Ambient subspace S = R^d, basis = identity
    S_basis = np.eye(d)

    # Running
    F_basis = good_subspace(S_basis, P, args.k, args.eps)

    # Evaluate result
    total_dist = compute_total_distance(F_basis, P)
    print(f"Total ℓ₁ distance: {total_dist:.6f}")


if __name__ == "__main__":
    main()