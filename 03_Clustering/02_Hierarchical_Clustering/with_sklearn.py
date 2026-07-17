"""
Hierarchical Clustering (Agglomerative) — With scikit-learn

sklearn.cluster.AgglomerativeClustering + 덴드로그램 시각화.

References:
    - Ward, J. H. (1963). "Hierarchical Grouping to Optimize an Objective Function."
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.cluster import AgglomerativeClustering
from scipy.cluster.hierarchy import dendrogram, linkage


# --- Demo ---
if __name__ == "__main__":
    np.random.seed(42)

    # 3개 클러스터 데이터
    X0 = np.random.randn(40, 2) * 0.5 + np.array([0, 4])
    X1 = np.random.randn(40, 2) * 0.5 + np.array([4, 0])
    X2 = np.random.randn(40, 2) * 0.5 + np.array([-3, -1])
    X = np.vstack([X0, X1, X2])

    model = AgglomerativeClustering(n_clusters=3, linkage="ward")
    labels = model.fit_predict(X)

    print(f"n_clusters: {model.n_clusters}")
    print(f"Linkage: {model.linkage}")
    print(f"Cluster sizes: {[np.sum(labels == c) for c in range(model.n_clusters)]}")

    # 시각화
    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    # 클러스터 결과
    for c in range(model.n_clusters):
        cluster = X[labels == c]
        axes[0].scatter(cluster[:, 0], cluster[:, 1], alpha=0.6,
                        label=f"Cluster {c}")
    axes[0].set_title("Hierarchical Clustering (scikit-learn, Ward)")
    axes[0].set_xlabel("x1")
    axes[0].set_ylabel("x2")
    axes[0].legend()

    # 덴드로그램
    Z = linkage(X, method="ward")
    dendrogram(Z, ax=axes[1], truncate_mode="lastp", p=20,
               leaf_rotation=90, leaf_font_size=8)
    axes[1].set_title("Dendrogram (Ward linkage)")
    axes[1].set_xlabel("Sample index")
    axes[1].set_ylabel("Distance")

    plt.tight_layout()
    plt.savefig("03_Clustering/02_Hierarchical_Clustering/hc_sklearn.png",
                dpi=150)
    plt.show()
