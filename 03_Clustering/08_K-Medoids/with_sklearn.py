"""
K-Medoids (PAM) — With sklearn-extra

sklearn_extra.cluster.KMedoids를 사용한 K-Medoids 구현.
K-Means와의 이상치 강건성 비교.

References:
    - Kaufman, L. & Rousseeuw, P. J. (1987). "Clustering by Means of Medoids."
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import KMeans


# --- Demo ---
if __name__ == "__main__":
    np.random.seed(42)

    # 3개 클러스터 + 이상치
    X0 = np.random.randn(80, 2) * 0.5 + np.array([0, 5])
    X1 = np.random.randn(80, 2) * 0.5 + np.array([5, 0])
    X2 = np.random.randn(80, 2) * 0.5 + np.array([-4, -2])
    outliers = np.array([[10, 10], [-10, -10], [10, -10]])
    X = np.vstack([X0, X1, X2, outliers])

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # K-Means (이상치에 민감)
    km = KMeans(n_clusters=3, random_state=42, n_init=10)
    km_labels = km.fit_predict(X)
    for c in range(3):
        axes[0].scatter(X[km_labels == c, 0], X[km_labels == c, 1],
                        alpha=0.6, label=f"Cluster {c}")
    axes[0].scatter(km.cluster_centers_[:, 0], km.cluster_centers_[:, 1],
                    c='black', marker='X', s=200, label="Centroids")
    axes[0].set_title("K-Means (sensitive to outliers)")
    axes[0].set_xlabel("x1")
    axes[0].set_ylabel("x2")
    axes[0].legend()

    # K-Medoids
    try:
        from sklearn_extra.cluster import KMedoids
        kmed = KMedoids(n_clusters=3, random_state=42)
        kmed_labels = kmed.fit_predict(X)
        for c in range(3):
            axes[1].scatter(X[kmed_labels == c, 0], X[kmed_labels == c, 1],
                            alpha=0.6, label=f"Cluster {c}")
        axes[1].scatter(kmed.cluster_centers_[:, 0],
                        kmed.cluster_centers_[:, 1],
                        c='black', marker='D', s=150, label="Medoids")
        axes[1].set_title("K-Medoids (robust to outliers, sklearn-extra)")
        lib_used = "sklearn-extra"
    except ImportError:
        # sklearn-extra 미설치 시 from_scratch 모듈 사용
        import sys
        sys.path.insert(0, "03_Clustering/08_K-Medoids")
        from from_scratch import KMedoids as KMedoidsScratch
        kmed = KMedoidsScratch(k=3)
        kmed_labels = kmed.fit_predict(X)
        for c in range(3):
            axes[1].scatter(X[kmed_labels == c, 0], X[kmed_labels == c, 1],
                            alpha=0.6, label=f"Cluster {c}")
        medoid_pts = X[kmed.medoid_indices]
        axes[1].scatter(medoid_pts[:, 0], medoid_pts[:, 1],
                        c='black', marker='D', s=150, label="Medoids")
        axes[1].set_title("K-Medoids (robust to outliers, from scratch)")
        lib_used = "from_scratch (sklearn-extra not installed)"
        print("pip install scikit-learn-extra for sklearn_extra.cluster.KMedoids")

    axes[1].set_xlabel("x1")
    axes[1].set_ylabel("x2")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig("03_Clustering/08_K-Medoids/kmedoids_sklearn.png", dpi=150)
    plt.show()

    print(f"K-Medoids library: {lib_used}")
