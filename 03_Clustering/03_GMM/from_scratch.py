"""
Gaussian Mixture Model (GMM) — From Scratch

EM(Expectation-Maximization) 알고리즘으로 GMM을 구현합니다.
각 클러스터가 가우시안 분포를 따른다고 가정하는 확률적 클러스터링.

References:
    - Dempster, A. P. et al. (1977). "Maximum Likelihood from Incomplete Data via the EM Algorithm."
"""

import numpy as np
import matplotlib.pyplot as plt
from scipy.stats import multivariate_normal


class GMM:
    """가우시안 혼합 모델 (EM 알고리즘)."""

    def __init__(self, k: int = 3, max_iters: int = 100, tol: float = 1e-6):
        self.k = k
        self.max_iters = max_iters
        self.tol = tol
        self.weights = None     # 혼합 계수 π_k
        self.means = None       # 평균 μ_k
        self.covariances = None # 공분산 Σ_k

    def fit(self, X: np.ndarray) -> "GMM":
        n_samples, n_features = X.shape

        # 초기화
        indices = np.random.choice(n_samples, self.k, replace=False)
        self.means = X[indices].copy()
        self.covariances = np.array([np.eye(n_features)] * self.k)
        self.weights = np.ones(self.k) / self.k

        log_likelihood = -np.inf

        for _ in range(self.max_iters):
            # E-step: 각 점의 각 클러스터 소속 확률 (responsibility)
            responsibilities = self._e_step(X)

            # M-step: 파라미터 업데이트
            self._m_step(X, responsibilities)

            # 로그 우도 수렴 확인
            new_log_likelihood = self._log_likelihood(X)
            if abs(new_log_likelihood - log_likelihood) < self.tol:
                break
            log_likelihood = new_log_likelihood

        return self

    def _e_step(self, X: np.ndarray) -> np.ndarray:
        n_samples = X.shape[0]
        responsibilities = np.zeros((n_samples, self.k))
        for c in range(self.k):
            responsibilities[:, c] = self.weights[c] * \
                multivariate_normal.pdf(X, self.means[c], self.covariances[c],
                                        allow_singular=True)
        # 정규화
        row_sums = responsibilities.sum(axis=1, keepdims=True)
        responsibilities /= (row_sums + 1e-300)
        return responsibilities

    def _m_step(self, X: np.ndarray, responsibilities: np.ndarray):
        n_samples = X.shape[0]
        for c in range(self.k):
            r_c = responsibilities[:, c]
            N_c = r_c.sum()

            # 가중 평균
            self.means[c] = (r_c[:, None] * X).sum(axis=0) / (N_c + 1e-300)

            # 가중 공분산
            diff = X - self.means[c]
            self.covariances[c] = (r_c[:, None] * diff).T @ diff / \
                (N_c + 1e-300)
            # 수치 안정성을 위해 작은 값 추가
            self.covariances[c] += 1e-6 * np.eye(X.shape[1])

            # 혼합 계수
            self.weights[c] = N_c / n_samples

    def _log_likelihood(self, X: np.ndarray) -> float:
        ll = np.zeros(X.shape[0])
        for c in range(self.k):
            ll += self.weights[c] * multivariate_normal.pdf(
                X, self.means[c], self.covariances[c], allow_singular=True
            )
        return np.sum(np.log(ll + 1e-300))

    def predict(self, X: np.ndarray) -> np.ndarray:
        responsibilities = self._e_step(X)
        return np.argmax(responsibilities, axis=1)

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._e_step(X)


# --- Demo ---
if __name__ == "__main__":
    np.random.seed(42)

    # 3개 가우시안 클러스터 (서로 다른 공분산)
    X0 = np.random.randn(100, 2) @ np.array([[1, 0.5], [0.5, 1]]) + [0, 5]
    X1 = np.random.randn(100, 2) @ np.array([[1, -0.3], [-0.3, 0.5]]) + [5, 0]
    X2 = np.random.randn(100, 2) * 0.5 + np.array([-4, -1])
    X = np.vstack([X0, X1, X2])

    model = GMM(k=3)
    model.fit(X)
    labels = model.predict(X)

    print(f"K = {model.k}")
    print(f"Weights: {model.weights}")
    for c in range(model.k):
        print(f"Cluster {c}: mean={model.means[c].round(2)}")

    # 시각화
    plt.figure(figsize=(8, 6))
    for c in range(model.k):
        cluster = X[labels == c]
        plt.scatter(cluster[:, 0], cluster[:, 1], alpha=0.6,
                    label=f"Cluster {c}")
    plt.scatter(model.means[:, 0], model.means[:, 1],
                c='black', marker='X', s=200, label="Means")
    plt.title("GMM Clustering (from scratch, EM)")
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.legend()
    plt.tight_layout()
    plt.savefig("03_Clustering/03_GMM/gmm_scratch.png", dpi=150)
    plt.show()
