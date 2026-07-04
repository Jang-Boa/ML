"""
Bayesian Linear Regression — From Scratch

사전 분포(prior)와 데이터를 결합하여 사후 분포(posterior)를 계산합니다.
Prior:     p(w) = N(w | m₀, S₀)
Likelihood: p(y|X,w) = N(y | Xw, σ²I)
Posterior:  p(w|X,y) = N(w | mₙ, Sₙ)
  Sₙ = (S₀⁻¹ + (1/σ²) X^T X)⁻¹
  mₙ = Sₙ (S₀⁻¹ m₀ + (1/σ²) X^T y)

References:
    - Lindley & Smith (1972)
"""

import numpy as np
import matplotlib.pyplot as plt


class BayesianLinearRegression:
    """Conjugate prior 기반 베이지안 선형 회귀."""

    def __init__(self, alpha: float = 1.0, beta: float = 1.0):
        self.alpha = alpha  # prior precision (1/σ²_prior)
        self.beta = beta    # noise precision (1/σ²_noise)
        self.mean = None    # 사후 평균 (mₙ)
        self.cov = None     # 사후 공분산 (Sₙ)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "BayesianLinearRegression":
        X_b = np.c_[np.ones(X.shape[0]), X]
        n_features = X_b.shape[1]

        # Prior: N(0, (1/alpha)I)
        S0_inv = self.alpha * np.eye(n_features)
        m0 = np.zeros(n_features)

        # Posterior
        self.cov = np.linalg.inv(S0_inv + self.beta * X_b.T @ X_b)
        self.mean = self.cov @ (S0_inv @ m0 + self.beta * X_b.T @ y)

        return self

    def predict(self, X: np.ndarray, return_std: bool = False):
        X_b = np.c_[np.ones(X.shape[0]), X]
        y_mean = X_b @ self.mean

        if return_std:
            # 예측 분산 = noise variance + model uncertainty
            y_var = (1 / self.beta) + np.sum(X_b @ self.cov * X_b, axis=1)
            return y_mean, np.sqrt(y_var)
        return y_mean


# --- Demo ---
if __name__ == "__main__":
    np.random.seed(42)

    # 데이터 생성
    X = np.sort(2 * np.random.rand(30) - 1)
    y = 2 * X + 1 + np.random.randn(30) * 0.3

    model = BayesianLinearRegression(alpha=1.0, beta=1 / 0.3**2)
    model.fit(X.reshape(-1, 1), y)

    print(f"Posterior mean (weights): {model.mean}")
    print(f"Expected: ~[1.0, 2.0] (intercept, slope)")

    # 예측 + 불확실성
    X_line = np.linspace(-1.5, 1.5, 200).reshape(-1, 1)
    y_mean, y_std = model.predict(X_line, return_std=True)

    plt.figure(figsize=(10, 6))
    plt.scatter(X, y, color="black", zorder=5, label="Data")
    plt.plot(X_line, y_mean, color="red", linewidth=2, label="Posterior mean")
    for k in [1, 2]:
        plt.fill_between(
            X_line.squeeze(),
            y_mean - k * y_std,
            y_mean + k * y_std,
            alpha=0.15, color="red",
            label=f"±{k}σ",
        )
    plt.xlabel("X")
    plt.ylabel("y")
    plt.title("Bayesian Linear Regression (from scratch)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("06_Bayesian_Linear_Regression/bayesian_scratch.png", dpi=150)
    plt.show()
