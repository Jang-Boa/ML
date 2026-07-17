"""
HDBSCAN — With hdbscan / scikit-learn

hdbscan 라이브러리 또는 sklearn.cluster.HDBSCAN을 사용한 구현.

References:
    - Campello, R. J. G. B. et al. (2013). "Density-Based Clustering Based on Hierarchical Density Estimates."
"""

import numpy as np
import matplotlib.pyplot as plt


# --- Demo ---
if __name__ == "__main__":
    np.random.seed(42)

    # 다양한 밀도의 클러스터 + 노이즈
    X0 = np.random.randn(80, 2) * 0.3 + np.array([0, 4])
    X1 = np.random.randn(120, 2) * 0.8 + np.array([5, 0])
    X2 = np.random.randn(50, 2) * 0.2 + np.array([-3, -1])
    noise = np.random.uniform(-6, 8, (15, 2))
    X = np.vstack([X0, X1, X2, noise])

    # sklearn >= 1.3 에서 HDBSCAN 지원
    try:
        from sklearn.cluster import HDBSCAN
        model = HDBSCAN(min_cluster_size=10, min_samples=5)
        labels = model.fit_predict(X)
        lib_name = "sklearn.cluster.HDBSCAN"
    except ImportError:
        try:
            import hdbscan
            model = hdbscan.HDBSCAN(min_cluster_size=10, min_samples=5)
            labels = model.fit_predict(X)
            lib_name = "hdbscan"
        except ImportError:
            print("HDBSCAN not available.")
            print("Install: pip install hdbscan  or  upgrade sklearn >= 1.3")
            exit()

    n_clusters = len(set(labels) - {-1})
    n_noise = np.sum(labels == -1)
    print(f"[{lib_name}]")
    print(f"Clusters found: {n_clusters}")
    print(f"Noise points: {n_noise}")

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
    plt.title(f"HDBSCAN ({lib_name})")
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.legend()
    plt.tight_layout()
    plt.savefig("03_Clustering/07_HDBSCAN/hdbscan_sklearn.png", dpi=150)
    plt.show()
