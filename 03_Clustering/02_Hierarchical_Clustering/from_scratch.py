"""
Hierarchical Clustering (Agglomerative) — From Scratch

상향식(bottom-up) 계층적 클러스터링을 NumPy만 사용하여 구현합니다.
각 점을 개별 클러스터로 시작하여, 가장 가까운 클러스터 쌍을 반복적으로 병합.

References:
    - Ward, J. H. (1963). "Hierarchical Grouping to Optimize an Objective Function."
"""

import numpy as np
import matplotlib.pyplot as plt


class AgglomerativeClustering:
    """상향식 계층적 클러스터링 (Single Linkage)."""

    def __init__(self, n_clusters: int = 3, linkage: str = "single"):
        self.n_clusters = n_clusters
        self.linkage = linkage
        self.labels = None
        self.merge_history = []  # (i, j, distance) 기록

    def _distance(self, cluster_a: np.ndarray,
                  cluster_b: np.ndarray) -> float:
        if self.linkage == "single":
            # 최소 거리 (가장 가까운 점 쌍)
            dists = np.linalg.norm(
                cluster_a[:, None] - cluster_b[None, :], axis=2
            )
            return np.min(dists)
        elif self.linkage == "complete":
            # 최대 거리 (가장 먼 점 쌍)
            dists = np.linalg.norm(
                cluster_a[:, None] - cluster_b[None, :], axis=2
            )
            return np.max(dists)
        else:  # average
            dists = np.linalg.norm(
                cluster_a[:, None] - cluster_b[None, :], axis=2
            )
            return np.mean(dists)

    def fit(self, X: np.ndarray) -> "AgglomerativeClustering":
        n_samples = X.shape[0]
        # 각 점을 개별 클러스터로 초기화
        clusters = {i: X[i:i+1] for i in range(n_samples)}
        cluster_ids = list(range(n_samples))
        label_map = {i: i for i in range(n_samples)}

        while len(clusters) > self.n_clusters:
            # 가장 가까운 클러스터 쌍 찾기
            min_dist = float('inf')
            merge_i, merge_j = None, None
            keys = list(clusters.keys())

            for idx_a in range(len(keys)):
                for idx_b in range(idx_a + 1, len(keys)):
                    d = self._distance(clusters[keys[idx_a]],
                                       clusters[keys[idx_b]])
                    if d < min_dist:
                        min_dist = d
                        merge_i, merge_j = keys[idx_a], keys[idx_b]

            # 병합
            self.merge_history.append((merge_i, merge_j, min_dist))
            clusters[merge_i] = np.vstack([clusters[merge_i],
                                           clusters[merge_j]])
            # merge_j에 속한 점들의 레이블을 merge_i로 변경
            for k, v in label_map.items():
                if v == merge_j:
                    label_map[k] = merge_i
            del clusters[merge_j]

        # 레이블을 0, 1, 2, ... 로 재매핑
        unique_labels = sorted(set(label_map.values()))
        remap = {old: new for new, old in enumerate(unique_labels)}
        self.labels = np.array([remap[label_map[i]]
                                for i in range(n_samples)])
        return self

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        self.fit(X)
        return self.labels


# --- Demo ---
if __name__ == "__main__":
    np.random.seed(42)

    # 3개 클러스터 데이터
    X0 = np.random.randn(40, 2) * 0.5 + np.array([0, 4])
    X1 = np.random.randn(40, 2) * 0.5 + np.array([4, 0])
    X2 = np.random.randn(40, 2) * 0.5 + np.array([-3, -1])
    X = np.vstack([X0, X1, X2])

    model = AgglomerativeClustering(n_clusters=3, linkage="single")
    labels = model.fit_predict(X)

    print(f"n_clusters: {model.n_clusters}")
    print(f"Linkage: {model.linkage}")
    print(f"Cluster sizes: {[np.sum(labels == c) for c in range(model.n_clusters)]}")

    # 시각화
    plt.figure(figsize=(8, 6))
    for c in range(model.n_clusters):
        cluster = X[labels == c]
        plt.scatter(cluster[:, 0], cluster[:, 1], alpha=0.6,
                    label=f"Cluster {c}")
    plt.title("Hierarchical Clustering (from scratch, single linkage)")
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.legend()
    plt.tight_layout()
    plt.savefig("03_Clustering/02_Hierarchical_Clustering/hc_scratch.png",
                dpi=150)
    plt.show()
