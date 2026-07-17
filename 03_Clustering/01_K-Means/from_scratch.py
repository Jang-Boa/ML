"""
K-Means Clustering — From Scratch

중심점(centroid) 기반 클러스터링을 NumPy만 사용하여 구현합니다.
반복적으로 할당(assign)과 업데이트(update)를 수행.

References:
    - Lloyd, S. (1957/1982). "Least Squares Quantization in PCM."
"""

import numpy as np
import matplotlib.pyplot as plt


class KMeans:
    """K-Means 클러스터링."""

    def __init__(self, k: int = 3, max_iters: int = 100, tol: float = 1e-4):
        self.k = k
        self.max_iters = max_iters
        self.tol = tol
        self.centroids = None
        self.labels = None

    def fit(self, X: np.ndarray) -> "KMeans":
        n_samples = X.shape[0]

        # 초기 중심점: 랜덤으로 k개 선택
        indices = np.random.choice(n_samples, self.k, replace=False)
        self.centroids = X[indices].copy()

        for _ in range(self.max_iters):
            # 1) 할당: 각 점을 가장 가까운 중심점에 배정
            self.labels = self._assign(X)

            # 2) 업데이트: 각 클러스터의 평균을 새 중심점으로
            new_centroids = np.array([
                X[self.labels == c].mean(axis=0) if np.sum(self.labels == c) > 0
                else self.centroids[c]
                for c in range(self.k)
            ])

            # 수렴 확인
            if np.all(np.abs(new_centroids - self.centroids) < self.tol):
                break
            self.centroids = new_centroids

        return self

    def _assign(self, X: np.ndarray) -> np.ndarray:
        # 각 점과 모든 중심점 간 거리 계산
        distances = np.array([np.linalg.norm(X - c, axis=1)
                              for c in self.centroids])
        return np.argmin(distances, axis=0)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return self._assign(X)

    def inertia(self, X: np.ndarray) -> float:
        """Within-cluster sum of squares (WCSS)."""
        labels = self._assign(X)
        return sum(np.sum((X[labels == c] - self.centroids[c]) ** 2)
                   for c in range(self.k))


# --- Demo ---
if __name__ == "__main__":
    np.random.seed(42)

    # 3개 클러스터 데이터 생성
    X0 = np.random.randn(100, 2) + np.array([0, 5])
    X1 = np.random.randn(100, 2) + np.array([5, 0])
    X2 = np.random.randn(100, 2) + np.array([-5, 0])
    X = np.vstack([X0, X1, X2])

    model = KMeans(k=3)
    model.fit(X)

    labels = model.labels
    print(f"K = {model.k}")
    print(f"Inertia (WCSS): {model.inertia(X):.2f}")
    print(f"Centroids:\n{model.centroids}")

    # 시각화
    plt.figure(figsize=(8, 6))
    for c in range(model.k):
        cluster = X[labels == c]
        plt.scatter(cluster[:, 0], cluster[:, 1], alpha=0.6,
                    label=f"Cluster {c}")
    plt.scatter(model.centroids[:, 0], model.centroids[:, 1],
                c='black', marker='X', s=200, label="Centroids")
    plt.title("K-Means Clustering (from scratch)")
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.legend()
    plt.tight_layout()
    plt.savefig("03_Clustering/01_K-Means/kmeans_scratch.png", dpi=150)
    plt.show()
