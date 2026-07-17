"""
Gaussian Naive Bayes — From Scratch

베이즈 정리 + 조건부 독립 가정을 사용한 분류기를 NumPy만 사용하여 구현합니다.
각 특성이 클래스별로 가우시안 분포를 따른다고 가정.

References:
    - 베이즈 정리: Bayes (1763)
    - Naive Bayes 분류: 1960s (패턴 인식 분야)
"""

import numpy as np
import matplotlib.pyplot as plt


class GaussianNaiveBayes:
    """가우시안 나이브 베이즈 분류기."""

    def __init__(self):
        self.classes = None
        self.mean = {}      # 클래스별 각 특성의 평균
        self.var = {}       # 클래스별 각 특성의 분산
        self.priors = {}    # 클래스별 사전 확률

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GaussianNaiveBayes":
        self.classes = np.unique(y)
        for c in self.classes:
            X_c = X[y == c]
            self.mean[c] = np.mean(X_c, axis=0)
            self.var[c] = np.var(X_c, axis=0)
            self.priors[c] = X_c.shape[0] / X.shape[0]
        return self

    def _gaussian_log_likelihood(self, x: np.ndarray, mean: np.ndarray,
                                 var: np.ndarray) -> float:
        # log P(x|c) = sum of log N(x_j | mean_j, var_j)
        eps = 1e-9  # 분산이 0일 때 방지
        return -0.5 * np.sum(
            np.log(2 * np.pi * (var + eps)) + (x - mean) ** 2 / (var + eps)
        )

    def _predict_single(self, x: np.ndarray) -> int:
        # log P(c|x) ∝ log P(x|c) + log P(c)
        posteriors = {}
        for c in self.classes:
            log_prior = np.log(self.priors[c])
            log_likelihood = self._gaussian_log_likelihood(
                x, self.mean[c], self.var[c]
            )
            posteriors[c] = log_prior + log_likelihood
        return max(posteriors, key=posteriors.get)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.array([self._predict_single(x) for x in X])

    def accuracy(self, X: np.ndarray, y: np.ndarray) -> float:
        return np.mean(self.predict(X) == y)


# --- Demo ---
if __name__ == "__main__":
    np.random.seed(42)

    # 3클래스 2D 데이터 생성
    n = 100
    X0 = np.random.randn(n, 2) * 0.8 + np.array([0, 3])
    X1 = np.random.randn(n, 2) * 1.2 + np.array([-3, -1])
    X2 = np.random.randn(n, 2) * 0.6 + np.array([3, -1])
    X = np.vstack([X0, X1, X2])
    y = np.array([0] * n + [1] * n + [2] * n)

    model = GaussianNaiveBayes()
    model.fit(X, y)

    y_pred = model.predict(X)
    acc = model.accuracy(X, y)
    print(f"Accuracy: {acc:.4f}")

    for c in model.classes:
        print(f"Class {c}: mean={model.mean[c]}, var={model.var[c]}")

    # 결정 경계 시각화
    h = 0.3
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    plt.figure(figsize=(8, 6))
    plt.contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.RdYlBu)
    plt.scatter(X0[:, 0], X0[:, 1], alpha=0.6, label="Class 0")
    plt.scatter(X1[:, 0], X1[:, 1], alpha=0.6, label="Class 1")
    plt.scatter(X2[:, 0], X2[:, 1], alpha=0.6, label="Class 2")
    plt.title("Gaussian Naive Bayes (from scratch)")
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.legend()
    plt.tight_layout()
    plt.savefig("02_Classification/03_Naive_Bayes/nb_scratch.png", dpi=150)
    plt.show()
