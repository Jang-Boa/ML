"""
Ridge Regression (L2 Regularization) — From Scratch

릿지 회귀를 NumPy만 사용하여 구현합니다.
해: β = (X^T X + λI)^(-1) X^T y

References:
    - Hoerl & Kennard (1970)
"""

import numpy as np
import matplotlib.pyplot as plt


class RidgeRegression:
    """정규방정식 기반 릿지 회귀."""

    def __init__(self, alpha: float = 1.0):
        self.alpha = alpha  # 정규화 강도 (λ)
        self.coefficients = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RidgeRegression":
        X_b = np.c_[np.ones(X.shape[0]), X]
        n_features = X_b.shape[1]

        # λI (intercept에는 정규화 적용 안 함)
        reg_matrix = self.alpha * np.eye(n_features)
        reg_matrix[0, 0] = 0  # bias에는 페널티 없음

        self.coefficients = np.linalg.inv(X_b.T @ X_b + reg_matrix) @ X_b.T @ y
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_b = np.c_[np.ones(X.shape[0]), X]
        return X_b @ self.coefficients

    @property
    def intercept(self) -> float:
        return self.coefficients[0]

    @property
    def weights(self) -> np.ndarray:
        return self.coefficients[1:]

    def r_squared(self, X: np.ndarray, y: np.ndarray) -> float:
        y_pred = self.predict(X)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        return 1 - ss_res / ss_tot


# --- Demo ---
if __name__ == "__main__":
    np.random.seed(42)

    # 다중공선성이 있는 데이터
    n_samples = 100
    X1 = np.random.randn(n_samples)
    X2 = X1 + np.random.randn(n_samples) * 0.1  # X1과 거의 동일
    X3 = np.random.randn(n_samples)
    X = np.column_stack([X1, X2, X3])
    y = 2 * X1 + 3 * X3 + np.random.randn(n_samples) * 0.5

    # alpha 값에 따른 계수 변화
    alphas = np.logspace(-3, 3, 50)
    coefs = []
    for alpha in alphas:
        model = RidgeRegression(alpha=alpha)
        model.fit(X, y)
        coefs.append(model.weights.copy())

    coefs = np.array(coefs)

    plt.figure(figsize=(10, 6))
    for i in range(X.shape[1]):
        plt.plot(alphas, coefs[:, i], label=f"Feature {i}")
    plt.xscale("log")
    plt.xlabel("Alpha (λ)")
    plt.ylabel("Coefficient value")
    plt.title("Ridge Regression — Coefficient paths (from scratch)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("05_Ridge_Regression/ridge_scratch.png", dpi=150)
    plt.show()
