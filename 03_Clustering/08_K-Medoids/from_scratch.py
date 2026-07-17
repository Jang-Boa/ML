"""
K-Medoids (PAM) — From Scratch

K-Means의 변형으로, 중심점(centroid) 대신 실제 데이터 포인트(medoid)를 사용.
이상치에 더 강건하다.

References:
    - Kaufman, L. & Rousseeuw, P. J. (1987). "Clustering by Means of Medoids."
"""

import numpy as np
import matplotlib.pyplot as plt


class KMedoids:
    """K-Medoids (PAM: Partitioning Around Medoids)."""

    def __init__(self, k: int = 3, max_iters: int = 100):
        self.k = k
        self.max_iters = max_iters
        self.medoid_indices = None
        self.labels = None

    def fit(self, X: np.ndarray) -> "KMedoids":
        n_samples = X.shape[0]
        dist_matrix = np.linalg.norm(X[:, None] - X[None, :], axis=2)

        # 초기 medoids: 랜덤 선택
        self.medoid_indices = np.random.choice(n_samples, self.k,
                                                replace=False)

        for _ in range(self.max_iters):
            # 할당: 각 점을 가장 가까운 medoid에 배정
            dists_to_medoids = dist_matrix[:, self.medoid_indices]
            self.labels = np.argmin(dists_to_medoids, axis=1)

            # 업데이트: 각 클러스터에서 총 거리를 최소화하는 점을 새 medoid로
            new_medoids = self.medoid_indices.copy()
            for c in range(self.k):
                cluster_indices = np.where(self.labels == c)[0]
                if len(cluster_indices) == 0:
                    continue
                # 클러스터 내 모든 점에 대한 총 거리 계산
                cluster_dists = dist_matrix[np.ix_(cluster_indices,
                                                    cluster_indices)]
                total_dists = cluster_dists.sum(axis=1)
                best_idx = cluster_indices[np.argmin(total_dists)]
                new_medoids[c] = best_idx

            # 수렴 확인
            if np.array_equal(new_medoids, self.medoid_indices):
                break
            self.medoid_indices = new_medoids

        return self

    @property
    def medoids(self):
        return None  # fit 후 X를 별도로 저장하지 않음

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        self.fit(X)
        return self.labels

    def inertia(self, X: np.ndarray) -> float:
        medoids = X[self.medoid_indices]
        total = 0
        for c in range(self.k):
            cluster = X[self.labels == c]
            total += np.sum(np.linalg.norm(cluster - medoids[c], axis=1))
        return total


# --- Demo ---
if __name__ == "__main__":
    np.random.seed(42)

    # 3개 클러스터 + 이상치
    X0 = np.random.randn(80, 2) * 0.5 + np.array([0, 5])
    X1 = np.random.randn(80, 2) * 0.5 + np.array([5, 0])
    X2 = np.random.randn(80, 2) * 0.5 + np.array([-4, -2])
    outliers = np.array([[10, 10], [-10, -10], [10, -10]])  # 이상치
    X = np.vstack([X0, X1, X2, outliers])

    model = KMedoids(k=3)
    labels = model.fit_predict(X)

    print(f"K = {model.k}")
    print(f"Medoid indices: {model.medoid_indices}")
    print(f"Medoid coordinates:")
    for i, idx in enumerate(model.medoid_indices):
        print(f"  Cluster {i}: {X[idx].round(2)}")
    print(f"Total distance: {model.inertia(X):.2f}")

    # 시각화
    plt.figure(figsize=(8, 6))
    for c in range(model.k):
        cluster = X[labels == c]
        plt.scatter(cluster[:, 0], cluster[:, 1], alpha=0.6,
                    label=f"Cluster {c}")
    medoid_pts = X[model.medoid_indices]
    plt.scatter(medoid_pts[:, 0], medoid_pts[:, 1],
                c='black', marker='D', s=150, label="Medoids")
    plt.title("K-Medoids / PAM (from scratch)")
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.legend()
    plt.tight_layout()
    plt.savefig("03_Clustering/08_K-Medoids/kmedoids_scratch.png", dpi=150)
    plt.show()
