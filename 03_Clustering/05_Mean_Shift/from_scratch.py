"""
Mean Shift Clustering — From Scratch

커널 밀도 추정의 모드(mode)를 찾아 클러스터링하는 알고리즘.
각 점을 밀도가 높은 방향으로 반복적으로 이동(shift).

References:
    - Fukunaga, K. & Hostetler, L. (1975). "The Estimation of the Gradient of a Density Function."
    - Comaniciu, D. & Meer, P. (2002). "Mean Shift: A Robust Approach Toward Feature Space Analysis."
"""

import numpy as np
import matplotlib.pyplot as plt


class MeanShift:
    """Mean Shift 클러스터링 (가우시안 커널)."""

    def __init__(self, bandwidth: float = 1.0, max_iters: int = 300,
                 tol: float = 1e-5):
        self.bandwidth = bandwidth
        self.max_iters = max_iters
        self.tol = tol
        self.cluster_centers = None
        self.labels = None

    def _gaussian_kernel(self, distance: float) -> float:
        return np.exp(-0.5 * (distance / self.bandwidth) ** 2)

    def fit(self, X: np.ndarray) -> "MeanShift":
        n_samples = X.shape[0]
        # 각 점을 초기 위치로 설정
        points = X.copy()

        for _ in range(self.max_iters):
            new_points = np.zeros_like(points)
            for i in range(n_samples):
                # 커널 가중치 계산
                distances = np.linalg.norm(X - points[i], axis=1)
                weights = self._gaussian_kernel(distances)

                # 가중 평균으로 이동
                new_points[i] = np.sum(weights[:, None] * X, axis=0) / \
                    np.sum(weights)

            # 수렴 확인
            shift = np.linalg.norm(new_points - points, axis=1).max()
            points = new_points
            if shift < self.tol:
                break

        # 수렴한 점들을 클러스터로 그룹화
        self.cluster_centers, self.labels = self._merge_centers(points)
        return self

    def _merge_centers(self, points: np.ndarray):
        """가까운 수렴점들을 하나의 클러스터 중심으로 병합."""
        centers = []
        labels = np.full(len(points), -1)

        for i, p in enumerate(points):
            merged = False
            for j, c in enumerate(centers):
                if np.linalg.norm(p - c) < self.bandwidth:
                    labels[i] = j
                    # 중심 업데이트 (이동 평균)
                    n = np.sum(labels == j)
                    centers[j] = c + (p - c) / n
                    merged = True
                    break
            if not merged:
                labels[i] = len(centers)
                centers.append(p.copy())

        return np.array(centers), labels

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        self.fit(X)
        return self.labels


# --- Demo ---
if __name__ == "__main__":
    np.random.seed(42)

    # 3개 클러스터 (다른 밀도)
    X0 = np.random.randn(100, 2) * 0.5 + np.array([0, 5])
    X1 = np.random.randn(80, 2) * 0.8 + np.array([5, 0])
    X2 = np.random.randn(60, 2) * 0.4 + np.array([-4, -1])
    X = np.vstack([X0, X1, X2])

    model = MeanShift(bandwidth=1.5)
    labels = model.fit_predict(X)

    n_clusters = len(model.cluster_centers)
    print(f"Bandwidth: {model.bandwidth}")
    print(f"Clusters found: {n_clusters}")

    # 시각화
    plt.figure(figsize=(8, 6))
    for c in range(n_clusters):
        cluster = X[labels == c]
        plt.scatter(cluster[:, 0], cluster[:, 1], alpha=0.6,
                    label=f"Cluster {c}")
    plt.scatter(model.cluster_centers[:, 0], model.cluster_centers[:, 1],
                c='black', marker='X', s=200, label="Centers")
    plt.title("Mean Shift Clustering (from scratch)")
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.legend()
    plt.tight_layout()
    plt.savefig("03_Clustering/05_Mean_Shift/meanshift_scratch.png", dpi=150)
    plt.show()
