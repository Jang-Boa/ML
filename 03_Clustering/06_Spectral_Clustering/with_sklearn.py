"""
Spectral Clustering — With scikit-learn

sklearn.cluster.SpectralClustering을 사용한 스펙트럴 클러스터링.

References:
    - Ng, A. Y. et al. (2001). "On Spectral Clustering: Analysis and an Algorithm."
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import SpectralClustering, KMeans


# --- Demo ---
if __name__ == "__main__":
    np.random.seed(42)

    # 동심원 데이터
    n = 150
    theta = np.random.uniform(0, 2 * np.pi, n)
    r_inner = 1.0 + np.random.randn(n) * 0.1
    r_outer = 3.0 + np.random.randn(n) * 0.1
    X_inner = np.column_stack([r_inner * np.cos(theta),
                               r_inner * np.sin(theta)])
    X_outer = np.column_stack([r_outer * np.cos(theta),
                               r_outer * np.sin(theta)])
    X = np.vstack([X_inner, X_outer])

    # K-Means vs Spectral 비교
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # K-Means (실패 사례)
    km = KMeans(n_clusters=2, random_state=42, n_init=10)
    km_labels = km.fit_predict(X)
    for c in range(2):
        axes[0].scatter(X[km_labels == c, 0], X[km_labels == c, 1],
                        alpha=0.6, label=f"Cluster {c}")
    axes[0].set_title("K-Means (fails on concentric circles)")
    axes[0].set_xlabel("x1")
    axes[0].set_ylabel("x2")
    axes[0].legend()
    axes[0].set_aspect('equal')

    # Spectral Clustering (성공)
    sc = SpectralClustering(n_clusters=2, affinity='rbf', gamma=1.0,
                            random_state=42)
    sc_labels = sc.fit_predict(X)
    for c in range(2):
        axes[1].scatter(X[sc_labels == c, 0], X[sc_labels == c, 1],
                        alpha=0.6, label=f"Cluster {c}")
    axes[1].set_title("Spectral Clustering (handles concentric circles)")
    axes[1].set_xlabel("x1")
    axes[1].set_ylabel("x2")
    axes[1].legend()
    axes[1].set_aspect('equal')

    plt.tight_layout()
    plt.savefig("03_Clustering/06_Spectral_Clustering/spectral_sklearn.png",
                dpi=150)
    plt.show()

    print("[K-Means]  Cluster sizes:",
          [np.sum(km_labels == c) for c in range(2)])
    print("[Spectral] Cluster sizes:",
          [np.sum(sc_labels == c) for c in range(2)])
