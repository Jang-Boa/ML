"""
DBSCAN — From Scratch

밀도 기반 클러스터링을 NumPy만 사용하여 구현합니다.
eps 반경 내 min_samples 이상의 이웃을 가진 점을 core point로 정의.

References:
    - Ester, M. et al. (1996). "A Density-Based Algorithm for Discovering Clusters."
"""

import numpy as np
import matplotlib.pyplot as plt


class DBSCAN:
    """밀도 기반 클러스터링."""

    def __init__(self, eps: float = 0.5, min_samples: int = 5):
        self.eps = eps
        self.min_samples = min_samples
        self.labels = None

    def fit(self, X: np.ndarray) -> "DBSCAN":
        n_samples = X.shape[0]
        self.labels = np.full(n_samples, -1)  # -1 = 미방문/노이즈
        cluster_id = 0

        # 거리 행렬 (한 번만 계산)
        dist_matrix = np.linalg.norm(X[:, None] - X[None, :], axis=2)

        visited = np.zeros(n_samples, dtype=bool)

        for i in range(n_samples):
            if visited[i]:
                continue
            visited[i] = True

            # eps 반경 내 이웃 찾기
            neighbors = np.where(dist_matrix[i] <= self.eps)[0]

            if len(neighbors) < self.min_samples:
                # 노이즈 (나중에 border point로 변할 수 있음)
                continue

            # 새 클러스터 시작 (core point)
            self.labels[i] = cluster_id
            seed_set = list(neighbors)
            seed_set.remove(i)

            j = 0
            while j < len(seed_set):
                q = seed_set[j]
                if not visited[q]:
                    visited[q] = True
                    q_neighbors = np.where(dist_matrix[q] <= self.eps)[0]
                    if len(q_neighbors) >= self.min_samples:
                        # q도 core point → 이웃 확장
                        for nb in q_neighbors:
                            if nb not in seed_set:
                                seed_set.append(nb)

                if self.labels[q] == -1:
                    self.labels[q] = cluster_id
                j += 1

            cluster_id += 1

        return self

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        self.fit(X)
        return self.labels


# --- Demo ---
if __name__ == "__main__":
    np.random.seed(42)

    # 비구형 클러스터 (반달 모양) + 노이즈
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
    plt.title("DBSCAN Clustering (from scratch)")
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.legend()
    plt.tight_layout()
    plt.savefig("03_Clustering/04_DBSCAN/dbscan_scratch.png", dpi=150)
    plt.show()
