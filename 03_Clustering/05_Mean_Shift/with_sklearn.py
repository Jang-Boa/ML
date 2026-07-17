"""
Mean Shift Clustering — With scikit-learn

sklearn.cluster.MeanShift를 사용한 Mean Shift 구현.

References:
    - Fukunaga, K. & Hostetler, L. (1975)
    - Comaniciu, D. & Meer, P. (2002)
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import MeanShift, estimate_bandwidth


# --- Demo ---
if __name__ == "__main__":
    np.random.seed(42)

    # 3개 클러스터
    X0 = np.random.randn(100, 2) * 0.5 + np.array([0, 5])
    X1 = np.random.randn(80, 2) * 0.8 + np.array([5, 0])
    X2 = np.random.randn(60, 2) * 0.4 + np.array([-4, -1])
    X = np.vstack([X0, X1, X2])

    # 대역폭 자동 추정
    bandwidth = estimate_bandwidth(X, quantile=0.2)
    print(f"Estimated bandwidth: {bandwidth:.2f}")

    model = MeanShift(bandwidth=bandwidth)
    labels = model.fit_predict(X)

    n_clusters = len(model.cluster_centers_)
    print(f"Clusters found: {n_clusters}")

    # 시각화
    plt.figure(figsize=(8, 6))
    for c in range(n_clusters):
        cluster = X[labels == c]
        plt.scatter(cluster[:, 0], cluster[:, 1], alpha=0.6,
                    label=f"Cluster {c}")
    plt.scatter(model.cluster_centers_[:, 0], model.cluster_centers_[:, 1],
                c='black', marker='X', s=200, label="Centers")
    plt.title(f"Mean Shift (scikit-learn, bandwidth={bandwidth:.2f})")
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.legend()
    plt.tight_layout()
    plt.savefig("03_Clustering/05_Mean_Shift/meanshift_sklearn.png", dpi=150)
    plt.show()
