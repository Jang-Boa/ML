"""
Ordinary Least Squares (OLS) Regression — From Scratch

최소제곱법을 NumPy만 사용하여 구현합니다.
정규방정식(Normal Equation): β = (X^T X)^(-1) X^T y

References:
    - Legendre (1805), Gauss (1809)
"""

import numpy as np
import matplotlib.pyplot as plt


class OLSRegression:
    """Normal Equation 기반 OLS 회귀."""

    def __init__(self):
        self.coefficients = None  # β (weights + bias)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "OLSRegression":
        # 편향(bias)을 위해 1로 이루어진 열 추가
        X_b = np.c_[np.ones(X.shape[0]), X]
        # 정규방정식: β = (X^T X)^(-1) X^T y
        self.coefficients = np.linalg.inv(X_b.T @ X_b) @ X_b.T @ y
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

    # 데이터 생성: y = 3x + 7 + noise
    X = 2 * np.random.rand(100, 1)
    y = 3 * X.squeeze() + 7 + np.random.randn(100) * 0.5

    model = OLSRegression()
    model.fit(X, y)

    print(f"Intercept: {model.intercept:.4f} (expected ~7)")
    print(f"Weight:    {model.weights[0]:.4f} (expected ~3)")
    print(f"R²:        {model.r_squared(X, y):.4f}")

    # 시각화
    X_line = np.linspace(0, 2, 100).reshape(-1, 1)
    y_line = model.predict(X_line)

    plt.scatter(X, y, alpha=0.5, label="Data")
    plt.plot(X_line, y_line, color="red", linewidth=2, label="OLS fit")
    plt.xlabel("X")
    plt.ylabel("y")
    plt.title("OLS Regression (from scratch)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("01_OLS/ols_scratch.png", dpi=150)
    plt.show()
