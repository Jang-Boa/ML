"""
DBSCAN — With scikit-learn

sklearn.cluster.DBSCAN을 사용한 밀도 기반 클러스터링.

References:
    - Ester, M. et al. (1996). "A Density-Based Algorithm for Discovering Clusters."
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import DBSCAN


# --- Demo ---
if __name__ == "__main__":
    np.random.seed(42)

    # 비구형 클러스터 + 노이즈
    n = 150
    theta = np.linspace(0, np.pi, n)
    X0 = np.column_stack([np.cos(theta), np.sin(theta)]) + \
        np.random.randn(n, 2) * 0.08
    X1 = np.column_stack([1 - np.cos(theta), 0.5 - np.sin(theta)]) + \
        np.random.randn(n, 2) * 0.08
    noise = np.random.uniform(-1.5, 2.5, (20, 2))
    X = np.vstack([X0, X1, noise])

    model = DBSCAN(eps=0.2, min_samples=5)
    labels = model.fit_predict(X)

    n_clusters = len(set(labels) - {-1})
    n_noise = np.sum(labels == -1)
    print(f"eps: {model.eps}, min_samples: {model.min_samples}")
    print(f"Clusters found: {n_clusters}")
    print(f"Noise points: {n_noise}")
    print(f"Core samples: {len(model.core_sample_indices_)}")

    # 시각화
    plt.figure(figsize=(8, 6))
    unique_labels = set(labels)
    for label in sorted(unique_labels):
        mask = labels == label
        if label == -1:
            plt.scatter(X[mask, 0], X[mask, 1], c='gray', marker='x',
                        alpha=0.5, label="Noise")
        else:
            plt.scatter(X[mask, 0], X[mask, 1], alpha=0.6,
                        label=f"Cluster {label}")
    plt.title("DBSCAN Clustering (scikit-learn)")
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.legend()
    plt.tight_layout()
    plt.savefig("03_Clustering/04_DBSCAN/dbscan_sklearn.png", dpi=150)
    plt.show()
