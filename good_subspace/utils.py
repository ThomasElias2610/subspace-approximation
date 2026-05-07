import numpy as np


def compute_total_distance(F_basis: np.ndarray, P: np.ndarray) -> float:
    # Sum of Euclidean distances from each point to span(F_basis)
    proj = F_basis @ F_basis.T
    residuals = P - (proj @ P.T).T
    return np.linalg.norm(residuals, axis=1).sum()



# For the multiple experiments file

def compute_l1_error(F_basis, P):
    """
    Compute total L1 error (sum of distances from points to subspace)
    """
    # Project points onto subspace
    P_proj = P @ F_basis @ F_basis.T
    
    # Compute residuals
    residuals = P - P_proj
    
    # Sum of L2 norms (distances)
    return np.sum(np.linalg.norm(residuals, axis=1))

def compute_angle_error(F_basis, true_normal):
    """
    Compute angle error between fitted and true subspace
    For a line in 2D, we compare the normals
    
    NOTE: This function only works for 1D subspaces in 2D.
    For higher dimensional subspace comparisons, use principal angles.
    """
    # For a 1D subspace, the normal is perpendicular to the basis vector
    if F_basis.shape[1] == 1:
        fitted_normal = np.array([-F_basis[1, 0], F_basis[0, 0]])
    else:
        # For higher dimensions, would need different approach
        raise NotImplementedError("Angle error only implemented for 1D subspaces. Use principal angles for higher dimensions.")
    
    # Compute angle between normals
    cos_angle = np.abs(np.dot(fitted_normal, true_normal))
    cos_angle = np.clip(cos_angle, -1, 1)  # Numerical safety
    angle_rad = np.arccos(cos_angle)
    angle_deg = np.degrees(angle_rad)
    
    # Return smaller of angle or 180 angle
    return min(angle_deg, 180 - angle_deg)

def generate_noisy_line_data(n_points, noise_sigma):
    """
    Generate points around the line y = 2x + 1
    """
    X = np.random.uniform(-5, 5, n_points)
    y = 2 * X + 1 + np.random.normal(0, noise_sigma, n_points)
    return X, y

def generate_noisy_plane_data(n_points, noise_sigma):
    """
    Generate points around the plane z = 0.5x + 1.5y + 2
    """
    X = np.random.uniform(-5, 5, n_points)
    Y = np.random.uniform(-5, 5, n_points)
    Z = 0.5 * X + 1.5 * Y + 2 + np.random.normal(0, noise_sigma, n_points)
    return np.column_stack([X, Y, Z])