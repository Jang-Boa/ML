"""
Spectral Clustering — From Scratch

그래프 라플라시안의 고유벡터를 사용한 클러스터링을 NumPy만 사용하여 구현합니다.
비선형 구조(원형, 고리형 등)를 잘 분리.

References:
    - Ng, A. Y. et al. (2001). "On Spectral Clustering: Analysis and an Algorithm."
"""

import numpy as np
import matplotlib.pyplot as plt


class SpectralClustering:
    """스펙트럴 클러스터링 (정규화 라플라시안)."""

    def __init__(self, k: int = 2, sigma: float = 1.0):
        self.k = k
        self.sigma = sigma
        self.labels = None

    def _affinity_matrix(self, X: np.ndarray) -> np.ndarray:
        """RBF 커널 기반 유사도 행렬."""
        dist_sq = np.sum((X[:, None] - X[None, :]) ** 2, axis=2)
        return np.exp(-dist_sq / (2 * self.sigma ** 2))

    def _kmeans_simple(self, X: np.ndarray, k: int,
                       max_iters: int = 100) -> np.ndarray:
        """간단한 K-Means (내부용)."""
        indices = np.random.choice(X.shape[0], k, replace=False)
        centroids = X[indices].copy()
        for _ in range(max_iters):
            distances = np.array([np.linalg.norm(X - c, axis=1)
                                  for c in centroids])
            labels = np.argmin(distances, axis=0)
            new_centroids = np.array([
                X[labels == c].mean(axis=0) if np.sum(labels == c) > 0
                else centroids[c] for c in range(k)
            ])
            if np.allclose(centroids, new_centroids):
                break
            centroids = new_centroids
        return labels

    def fit(self, X: np.ndarray) -> "SpectralClustering":
        n = X.shape[0]

        # 1) 유사도 행렬 W
        W = self._affinity_matrix(X)
        np.fill_diagonal(W, 0)

        # 2) 차수 행렬 D
        D = np.diag(np.sum(W, axis=1))

        # 3) 정규화 라플라시안: L_sym = D^{-1/2} (D - W) D^{-1/2}
        D_inv_sqrt = np.diag(1.0 / np.sqrt(np.diag(D) + 1e-10))
        L = np.eye(n) - D_inv_sqrt @ W @ D_inv_sqrt

        # 4) 가장 작은 k개의 고유벡터
        eigenvalues, eigenvectors = np.linalg.eigh(L)
        U = eigenvectors[:, :self.k]

        # 5) 행 정규화
        norms = np.linalg.norm(U, axis=1, keepdims=True) + 1e-10
        U_normalized = U / norms

        # 6) K-Means로 클러스터링
        self.labels = self._kmeans_simple(U_normalized, self.k)
        return self

    def fit_predict(self, X: np.ndarray) -> np.ndarray:
        self.fit(X)
        return self.labels


# --- Demo ---
if __name__ == "__main__":
    np.random.seed(42)

    # 동심원 데이터 (K-Means로는 어려운 구조)
    n = 150
    theta = np.random.uniform(0, 2 * np.pi, n)
    r_inner = 1.0 + np.random.randn(n) * 0.1
    r_outer = 3.0 + np.random.randn(n) * 0.1
    X_inner = np.column_stack([r_inner * np.cos(theta),
                               r_inner * np.sin(theta)])
    X_outer = np.column_stack([r_outer * np.cos(theta),
                               r_outer * np.sin(theta)])
    X = np.vstack([X_inner, X_outer])

    model = SpectralClustering(k=2, sigma=0.8)
    labels = model.fit_predict(X)

    print(f"K = {model.k}, sigma = {model.sigma}")
    print(f"Cluster sizes: {[np.sum(labels == c) for c in range(model.k)]}")

    # 시각화
    plt.figure(figsize=(8, 6))
    for c in range(model.k):
        cluster = X[labels == c]
        plt.scatter(cluster[:, 0], cluster[:, 1], alpha=0.6,
                    label=f"Cluster {c}")
    plt.title("Spectral Clustering (from scratch)")
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.legend()
    plt.axis('equal')
    plt.tight_layout()
    plt.savefig("03_Clustering/06_Spectral_Clustering/spectral_scratch.png",
                dpi=150)
    plt.show()
