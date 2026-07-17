"""
K-Means Clustering — With scikit-learn

sklearn.cluster.KMeans를 사용한 K-Means 구현.

References:
    - Lloyd, S. (1957/1982). "Least Squares Quantization in PCM."
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans


# --- Demo ---
if __name__ == "__main__":
    np.random.seed(42)

    # 3개 클러스터 데이터 생성
    X0 = np.random.randn(100, 2) + np.array([0, 5])
    X1 = np.random.randn(100, 2) + np.array([5, 0])
    X2 = np.random.randn(100, 2) + np.array([-5, 0])
    X = np.vstack([X0, X1, X2])

    model = KMeans(n_clusters=3, random_state=42, n_init=10)
    model.fit(X)

    labels = model.labels_
    print(f"K = {model.n_clusters}")
    print(f"Inertia (WCSS): {model.inertia_:.2f}")
    print(f"Centroids:\n{model.cluster_centers_}")

    # 시각화
    plt.figure(figsize=(8, 6))
    for c in range(model.n_clusters):
        cluster = X[labels == c]
        plt.scatter(cluster[:, 0], cluster[:, 1], alpha=0.6,
                    label=f"Cluster {c}")
    plt.scatter(model.cluster_centers_[:, 0], model.cluster_centers_[:, 1],
                c='black', marker='X', s=200, label="Centroids")
    plt.title("K-Means Clustering (scikit-learn)")
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.legend()
    plt.tight_layout()
    plt.savefig("03_Clustering/01_K-Means/kmeans_sklearn.png", dpi=150)
    plt.show()
