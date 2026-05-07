import numpy as np
import matplotlib.pyplot as plt
from main import good_subspace
from sklearn.datasets import load_iris

#plt.style.use('seaborn-whitegrid')
plt.style.use('default')
plt.rcParams.update({
    'font.size': 12,
    'axes.labelsize': 14,
    'axes.titlesize': 16,
    'legend.fontsize': 12,
})

if __name__ == "__main__":
    # 1) Load Iris data (150 samples × 4 features)
    iris = load_iris()
    X = iris.data        # shape (150, 4)
    y = iris.target      # labels: 0,1,2
    target_names = iris.target_names

    # 2) Center the data (our algorithm fits through the origin)
    X_centered = X - X.mean(axis=0)

    # 3) Fit k=2 subspace with Good-Subspace (ε=0.1)
    F_iris = good_subspace(np.eye(4), X_centered, k=2, eps=0.1)
    # F_iris is (4×2), ambient basis

    # 4) Project each sample onto the 2D subspace
    coords = (F_iris.T @ X_centered.T).T  # shape (150, 2)

    # 5) Plot 2D scatter, colored by species
    fig, ax = plt.subplots(figsize=(7, 6))
    for species_id, color, label in zip([0, 1, 2],
                                        ['tab:blue', 'tab:green', 'tab:orange'],
                                        target_names):
        idxs = np.where(y == species_id)[0]
        ax.scatter(coords[idxs, 0], coords[idxs, 1],
                   color=color, alpha=0.7, label=label)

    ax.set_title("Iris Data Projected onto 2D Subspace (Good-Subspace)")
    ax.set_xlabel("Component 1")
    ax.set_ylabel("Component 2")
    ax.legend()
    plt.tight_layout()
    plt.savefig("iris_projection_good_subspace.png", dpi=300)
    plt.show()
