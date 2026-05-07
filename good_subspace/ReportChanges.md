Im going to do two parts of this, part 1 will be the current implementation we have (the explanation for test files will be in the PDF document). Part 2 will be from the start of the implementation so I can keep track with my changes.
So part 2 in the document tracks the current implementation structure of the project and logs the key changes made in each phase.



## Part 1: Current State Documentation

### 1. `main.py`

#### `good_subspace(S_basis: np.ndarray, P: np.ndarray, k: int, eps: float) -> np.ndarray`
Recursively computes a k-dimensional orthonormal basis \(F\) (shape d×k) approximating the best k-flat for points P within span(S_basis).  
- **Inputs:**  
  - `S_basis` (d×m): orthonormal basis of current subspace S⊆ℝᵈ  
  - `P` (n×d): data points  
  - `k` (1≤k≤m): target subspace dimension  
  - `eps` (0<ε<1): approximation parameter  
- **Output:** `F_basis` (d×k) orthonormal basis  
- **Rationale:** Implements the (1+ε)ᵏ-approximation from Shyamalkumar & Varadarajan (§3), alternating weighted line sampling and orthogonal-complement recursions.

#### `main()`  
CLI wrapper loading `input_csv`, calling `good_subspace` and printing total ℓ₁ distance.

---

### 2. `helpers.py`

#### `sample_weighted(P: np.ndarray, weights: np.ndarray) -> int`
Returns an index with probability proportional to `weights[i]`. Used to bias toward directions with large ℓ₁ weight.

#### `generate_random_lines(P: np.ndarray, S_basis: np.ndarray, eps: float) -> List[np.ndarray]`
Samples \(T = \lceil\frac1ε \log\frac1ε\rceil\) candidate lines in span(S_basis) via two-point segment mixing (ℓ₁-weighted). Returns each as an m-vector of subspace coordinates.

#### `orth_complement_line(u_coords: np.ndarray, S_basis: np.ndarray) -> np.ndarray`
Given a unit m-vector `u_coords`, returns an orthonormal (d×(m−1)) basis spanning \(S\cap u^\perp\), where \(u=S\_basis\,u\_coords\).

#### `project_onto_subspace(P: np.ndarray, basis: np.ndarray) -> np.ndarray`
Orthogonally projects rows of P onto span(basis). Validates `basis.T@basis≈I`.

---

### 3. `utils.py`

#### `compute_total_distance(F_basis: np.ndarray, P: np.ndarray) -> float`
Sum of Euclidean distances from each row of P to span(F_basis). Primary ℓ₁-error metric.

#### `compute_l1_error(F_basis: np.ndarray, P: np.ndarray)`
Alternate ℓ₁ error: ∑‖P – P·F·Fᵀ‖₂.

#### `compute_angle_error(F_basis: np.ndarray, true_normal: np.ndarray)`
2D‐specific angle error between fitted 1D basis and `true_normal`.

#### `generate_noisy_line_data(n_points, noise_sigma)`,  
`generate_noisy_plane_data(n_points, noise_sigma)`  
Synthetic data generators for line and plane experiments.

---

### 4. Visualization & Experiment Scripts

- **`visualize_2d_metrics.py`**: Single‐run 2D line fit with ℓ₁/angle/time metrics.  
- **`visualize_3d.py`**: 3D plane fitting and scatter+plane plot.  
- **`visualize_iris_projection.py`**: 4D→2D projection of Iris, colored by species.  
- **`visualize_parameter_sensitivity.py`**: Sweep ε ∈ {0.01,0.05,0.1,0.5}, plot error vs runtime.  
- **`visualize_robustness_noise.py`**: Sweep σ ∈ {0.1,0.5,1.0,2.0}, plot error bars.  
- **`run_multiple_experiments.py`**: Batch 10× runs, prints mean±std of all metrics + GS vs PCA ℓ₁ comparisons.

-----------------------------+-----------------------------+-----------------------------+-----------------------------
-----------------------------+-----------------------------+-----------------------------+-----------------------------
-----------------------------+-----------------------------+-----------------------------+-----------------------------
-----------------------------+-----------------------------+-----------------------------+-----------------------------

##  Part 2: Implementation Journey and some Key Fixes

This reports the first implementation I did, the purpose behind each component of the implementation.
I will be adding and changing depending on the work and tests.
---

### `__init__.py`

Empty file used to indicate that `good_subspace/` is a Python package.
This allows us to import functions like `from good_subspace.main import good_subspace`.

---

### `helpers.py`

#### `sample_weighted(P, weights)`

Samples a point index from `P` with probability proportional to its corresponding weight.
Used to bias line sampling toward “heavier” (larger norm) directions in the data.

#### `generate_random_lines(P, S_basis, eps)`

Generates \~`(1/eps) * log(1/eps)` random lines in the current subspace.
Each line is constructed by sampling a point `p`, projecting it into subspace coordinates, normalizing, and mapping it back to ambient space using `S_basis @ u`.

Ensures candidate lines are suitable for use at all recursion depths.

#### `orth_complement_line(u, S_basis)`

Computes a new basis `S′` that spans the orthogonal complement of direction `u` within the current subspace.
This is used to reduce dimensionality by removing one direction from consideration during recursion.

#### `project_onto_subspace(P, basis)`

Projects each point in `P` onto the span of the given orthonormal `basis`.
Used before the recursive call to ensure the input points lie in the reduced subspace.

---

### `utils.py`

#### `compute_total_distance(F_basis, P)`

Computes the total Euclidean (ℓ₂) distance from all points in `P` to the subspace defined by the orthonormal basis `F_basis`.
Used to evaluate the quality of the resulting subspace after fitting.

---

### `main.py`

#### `good_subspace(S_basis, P, k, eps)`

Recursive function that builds a `k`-dimensional subspace minimizing the total point-to-subspace distance within a factor of `(1+eps)^k`.

* **Base case (`k = 1`)**:
  Samples a set of random lines and returns one unit vector (as a `(d, 1)` basis).

* **Recursive case (`k > 1`)**:
  Picks a candidate direction `u`, removes it via orthogonal complement, projects all points into the smaller subspace, recurses on `k-1`, then joins the results.
  The final basis is orthonormalized using QR decomposition to maintain numerical stability.








**Fix in `generate_random_lines`**

* Re wrote the loop to *return unit vectors in ambient R^d*, not in the local subspace coordinates.

  ```python
  coeff = P[i] @ S_basis        # coords inside subspace  
  u     = coeff / ‖coeff‖       # unit in subspace  
  lines.append(S_basis @ u)     # map back to ambient
  ```
* Rationale: deeper recursion needs every candidate line expressed in the full space so that `orth_complement_line` works. The old version only worked when `S_basis = I`.
* Verified on random data with **k = 1…4**; `good_subspace` now returns the correct (d × k) basis each time and no dimension errors occur.

This way, every line vector I return is a proper unit vector in R^d that lies within the subspace, which is what orth_complement_line expects.


Noticed its missing the exact approach in the paper, so changed the generate_random_lines again, this what its do now:
"""
    Sample Θ((1/ε)·log(1/ε)) random unit‐vectors (lines) inside span(S_basis),
    exactly as described in Shyamalkumar & Varadarajan:
    
    1. Compute each point’s ℓ₁‐weight within the subspace S = span(S_basis).
       That weight for p_i is ∥S_basisᵀ p_i∥₁ (sum of absolute coordinates in S).
    2. Repeat T = ceil((1/ε)·log(1/ε)) times:
       a. Draw two indices i, j independently, each with probability ∝ weight[i].
       b. Let p = P[i], q = P[j].  Project them into S and normalize:
          • coords_p = S_basisᵀ p   (an m‐vector)
          • v_p = (S_basis @ coords_p) / ‖coords_p‖₂   (unit in ℝᵈ)
          Similarly for coords_q, v_q.
       c. Draw α ∼ Uniform[0,1].  Let u_hat = (1−α)·v_p + α·v_q in ℝᵈ, then normalize
          u = u_hat / ‖u_hat‖₂.  Now u is a unit‐vector in the ambient ℝᵈ that lies in S.
       d. Convert u back to coordinates inside S: coord_u = S_basisᵀ u (an m‐vector).  
          Because u ∈ S and has unit ambient length, coord_u already has length 1.
       e. Append coord_u to our “lines” list.
    3. If no line was appended (extremely unlikely), fall back to the first column of S_basis.

    Returns
    -------
    lines : List of m‐vectors (each shape (m,)), where m = dim(S_basis).  
            Each m‐vector is a unit‐vector in the current subspace coordinates.
    """

  **Changed orth_complement_line**
  The purpose of it now:
  """
    Given:
      - u_coords: an m‐vector (the coordinates of a unit vector `u` in the current subspace)
      - S_basis: a (d × m) orthonormal basis of the subspace S

    We want to return an orthonormal basis (d × (m−1)) for the subspace
      S' = { x ∈ span(S_basis) : (u_ambient)^T x = 0 },
    where u_ambient = S_basis @ u_coords.

    Because u_coords are already the coordinates of u_ambient in S,
    we can directly use `u_coords` as the α in the paper:

        u_ambient = S_basis @ α,  where α = u_coords.

    Then S' corresponds to { α' in R^m : α^T α' = 0 }, so we take the null space
    of α^T x = 0 in R^m, and map those basis‐vectors back to ambient via S_basis.

    Returns
    -------
    S_prime_basis : np.ndarray, shape (d, m−1)
        Orthonormal columns spanning S ∩ (u_ambient)⊥.
    """

  **Changed most of main.py**
  updated good_subspace in main.py. So it ensures that at each recursion step we convert the chosen line’s coordinates (u) into an ambient‐space vector before stacking it with the recursive result (G). In other words, we treat:

  - u as an m‐vector of subspace coordinates (returned by generate_random_lines), so its ambient representation is S_basis @ u.

  - G_sub as a set of (m−1)×(k−1) coordinates in the subspace S′, which we lift via S_prime @ G_sub into ambient dimensions.

  So now the main.py:
  """
    Recursively computes a k‐dimensional ambient‐basis (d×k) that approximates
    the best k‐flat fitting P, restricted to span(S_basis).

    Inputs:
      S_basis : np.ndarray, shape (d, m)
          Orthonormal basis of the current ambient subspace S.
      P       : np.ndarray, shape (n, d)
          Data points in ℝ^d.
      k       : int
          Target subspace dimension, 1 ≤ k ≤ m.
      eps     : float
          Approximation parameter ε.

    Returns:
      F_basis : np.ndarray, shape (d, k)
          Orthonormal basis in ℝ^d whose span is the computed k‐flat.
    """

  **Changes in helpers.py**
  I had a value error, when all points are identical (in this case all‐zero), the computed l1‐weights are all zero and sample_weighted correctly raises a ValueError. To handle this edge case, I should detect “all weights zero” before attempting any sampling, and immediately return the fallback line.
   updated generate_random_lines so now its:
   """
    Sample Θ((1/ε)·log(1/ε)) random unit‐vectors (lines) inside span(S_basis),
    exactly following the paper—but with an early‐out if all weights are zero.

    1. Compute each point’s ℓ₁‐weight within S (sum of absolute coords in S_basis).
    2. If all weights == 0, return a single fallback line (first coordinate‐basis vector).
    3. Otherwise, repeat T = ceil((1/ε)·log(1/ε)) times:
       a. Draw i,j ∼ weights independently.
       b. Let v_p, v_q be ambient‐unit normals of P[i], P[j] in span(S).
       c. Pick α ∈ [0,1], set u_hat = (1−α) v_p + α v_q, normalize to u.
       d. Convert u to subspace coords, append.
    4. If no valid u was appended (rare), return the fallback.

    Returns
    -------
    lines : List of m‐vectors, each a unit vector in the subspace coordinates.
    """



**Changes to test more bugs in helpers.py:**
- Edge‐Case Guard in generate_random_lines:
We now check that eps lies strictly between 0 and 1 before computing T = ⌈(1/ε) log(1/ε)⌉, raising a ValueError otherwise. This prevents division by zero or negative‐log issues if someone mistakenly calls with eps ≤ 0 or eps ≥ 1.

- Unit‐Vector Guard in orth_complement_line:
We now explicitly check that u_coords has ℓ₂‐norm ≈ 1 before computing its null space. If not, we raise a ValueError. This ensures we never hand a non‐unit direction into an orthogonal‐complement routine.

- Orthonormal‐Basis Guard in project_onto_subspace:
We now verify that basis.T @ basis is (approximately) the identity before projecting. If not, we raise a ValueError. This prevents subtle bugs where a non‐orthonormal basis silently produces a wrong projection.

---

**Initial Coordinate-Space Bug**

- **I noticed:** `generate_random_lines` was returning full d-dimensional vectors, but the recursion routines expect m-dimensional *subspace* coordinates.
- **fix:** After normalizing in ambient space, I project back into the subspace via `coord_u = S_basis.T @ v_ambient` and append that m-vector. This resolved all dimension mismatches in deeper recursion.

---

**Matching the Paper’s Two-Point Sampling**

- **What I updated:** I rewrote `generate_random_lines` to follow exactly the paper’s Lemma 3.1:  
  1. Compute ℓ₁‐weights in the subspace.  
  2. Draw *two* points i,j i.i.d. by those weights.  
  3. Form a random mixture along their segment (α∼Unif[0,1]) and renormalize.  
  4. Convert back to subspace coords and collect.  
- so his change ensures the theoretical (1+ε)ᵏ guarantee holds, rather than my earlier heuristic.

---

**Edge-Case Guards**

- **Zero-weight early exit:** If all ℓ₁‐weights are zero, immediately return the first basis vector as a fallback.
- **`eps` validation:** Raise an error if ε ≤ 0 or ε ≥ 1 to avoid invalid sampling loops.
- **Unit-vector check in `orth_complement_line`:** Ensure any input coordinate `u_coords` has ‖u_coords‖₂ ≈ 1.
- **Orthonormal-basis check in `project_onto_subspace`:** Verify `basis.T @ basis ≈ I` before projecting.

---

**PCA Comparison and Outlier Tests**

- **Gaussian-noise test:** Verify Good-Subspace recovers direction within a loose 30° under mild noise (no L1 assert).
- **Outlier test:** Confirm that when 10% of points are extreme outliers, GS’s total ℓ₁ error is *strictly lower* than PCA’s.
- **Reasoning:** Shows PCA excels on pure Gaussian noise but fails on outliers, where Good-Subspace shines.

---
