"""
HDBSCAN (Simplified) — From Scratch

계층적 밀도 기반 클러스터링의 핵심 아이디어를 NumPy로 구현합니다.
Mutual Reachability Distance를 사용한 간소화 버전.

References:
    - Campello, R. J. G. B. et al. (2013). "Density-Based Clustering Based on Hierarchical Density Estimates."
"""

import numpy as np
import matplotlib.pyplot as plt


class HDBSCANSimple:
    """간소화된 HDBSCAN (핵심 아이디어 구현)."""

    def __init__(self, min_cluster_size: int = 5, min_samples: int = 5):
        self.min_cluster_size = min_cluster_size
        self.min_samples = min_samples
        self.labels = None

    def _core_distance(self, distances: np.ndarray, k: int) -> np.ndarray:
        """각 점의 core distance (k번째 이웃까지의 거리)."""
        sorted_dists = np.sort(distances, axis=1)
        return sorted_dists[:, k]

    def _mutual_reachability_distance(self, distances: np.ndarray,
                                       core_dists: np.ndarray) -> np.ndarray:
        """Mutual Reachability Distance 행렬."""
        n = len(core_dists)
        mrd = np.zeros((n, n))
        for i in range(n):
            for j in range(i + 1, n):
                mrd[i, j] = max(core_dists[i], core_dists[j],
                                distances[i, j])
                mrd[j, i] = mrd[i, j]
        return mrd

    def _minimum_spanning_tree(self, dist_matrix: np.ndarray):
        """Prim's 알고리즘으로 MST 구성."""
        n = dist_matrix.shape[0]
        in_tree = np.zeros(n, dtype=bool)
        min_edge = np.full(n, np.inf)
        parent = np.full(n, -1, dtype=int)
        edges = []

        min_edge[0] = 0
        for _ in range(n):
            # 트리에 아직 없는 점 중 최소 간선
            candidates = np.where(~in_tree)[0]
            u = candidates[np.argmin(min_edge[candidates])]
            in_tree[u] = True

            if parent[u] != -1:
                edges.append((parent[u], u, dist_matrix[parent[u], u]))

            for v in range(n):
                if not in_tree[v] and dist_matrix[u, v] < min_edge[v]:
                    min_edge[v] = dist_matrix[u, v]
                    parent[v] = u

        return sorted(edges, key=lambda x: x[2])

    def fit(self, X: np.ndarray) -> "HDBSCANSimple":
        n = X.shape[0]
        distances = np.linalg.norm(X[:, None] - X[None, :], axis=2)

        # Core distance 계산
        core_dists = self._core_distance(distances, self.min_samples)

        # Mutual Reachability Distance
        mrd = self._mutual_reachability_distance(distances, core_dists)

        # MST 구성
        mst_edges = self._minimum_spanning_tree(mrd)

        # 긴 간선부터 제거하여 클러스터 형성
        # DBSCAN 스타일 간소화: MST에서 간선을 끊어 클러스터 구성
        self.labels = np.arange(n)
        uf = list(range(n))  # Union-Find

        def find(x):
            while uf[x] != x:
                uf[x] = uf[uf[x]]
                x = uf[x]
            return x

        def union(a, b):
            ra, rb = find(a), find(b)
            if ra != rb:
                uf[ra] = rb

        # 적응적 임계값: 간선 거리의 통계 기반
        edge_dists = [e[2] for e in mst_edges]
        threshold = np.percentile(edge_dists, 90)

        # 짧은 간선만 연결
        for u, v, d in mst_edges:
            if d <= threshold:
                union(u, v)

        # 클러스터 레이블 할당
        roots = np.array([find(i) for i in range(n)])
        unique_roots, counts = np.unique(roots, return_counts=True)

        # 작은 클러스터는 노이즈(-1)로 표시
        self.labels = np.full(n, -1)
        cluster_id = 0
        for root, count in zip(unique_roots, counts):
            if count >= self.min_cluster_size:
                self.labels[roots == root] = cluster_id
                cluster_id += 1

        return self

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        self.fit(X)
        return self.labels


# --- Demo ---
if __name__ == "__main__":
    np.random.seed(42)

    # 다양한 밀도의 클러스터 + 노이즈
    X0 = np.random.randn(80, 2) * 0.3 + np.array([0, 4])
    X1 = np.random.randn(120, 2) * 0.8 + np.array([5, 0])
    X2 = np.random.randn(50, 2) * 0.2 + np.array([-3, -1])
    noise = np.random.uniform(-6, 8, (15, 2))
    X = np.vstack([X0, X1, X2, noise])

    model = HDBSCANSimple(min_cluster_size=10, min_samples=5)
    labels = model.fit_predict(X)

    n_clusters = len(set(labels) - {-1})
    n_noise = np.sum(labels == -1)
    print(f"min_cluster_size: {model.min_cluster_size}")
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
    plt.title("HDBSCAN (from scratch, simplified)")
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.legend()
    plt.tight_layout()
    plt.savefig("03_Clustering/07_HDBSCAN/hdbscan_scratch.png", dpi=150)
    plt.show()
