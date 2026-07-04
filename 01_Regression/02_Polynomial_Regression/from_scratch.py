"""
Polynomial Regression — From Scratch

다항 회귀를 NumPy만 사용하여 구현합니다.
특성 행렬을 [1, x, x², ..., x^d]로 확장한 뒤 OLS(정규방정식)를 적용합니다.

References:
    - Gergonne (1815)
"""

import numpy as np
import matplotlib.pyplot as plt


class PolynomialRegression:
    """다항 회귀 (정규방정식 기반)."""

    def __init__(self, degree: int = 2):
        self.degree = degree
        self.coefficients = None

    def _build_features(self, X: np.ndarray) -> np.ndarray:
        """X를 [1, x, x², ..., x^d] 형태로 변환."""
        X = X.flatten()
        return np.column_stack([X**i for i in range(self.degree + 1)])

    def fit(self, X: np.ndarray, y: np.ndarray) -> "PolynomialRegression":
        X_poly = self._build_features(X)
        # 정규방정식
        self.coefficients = np.linalg.inv(X_poly.T @ X_poly) @ X_poly.T @ y
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        X_poly = self._build_features(X)
        return X_poly @ self.coefficients

    def r_squared(self, X: np.ndarray, y: np.ndarray) -> float:
        y_pred = self.predict(X)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        return 1 - ss_res / ss_tot


# --- Demo ---
if __name__ == "__main__":
    np.random.seed(42)

    # 데이터 생성: y = 0.5x² - 2x + 1 + noise
    X = np.sort(4 * np.random.rand(80) - 2)
    y = 0.5 * X**2 - 2 * X + 1 + np.random.randn(80) * 0.5

    for degree in [1, 2, 5]:
        model = PolynomialRegression(degree=degree)
        model.fit(X, y)
        print(f"Degree {degree} — R²: {model.r_squared(X, y):.4f}")

    # 시각화 (degree=2)
    model = PolynomialRegression(degree=2)
    model.fit(X, y)

    X_line = np.linspace(-2, 2, 200)
    y_line = model.predict(X_line)

    plt.scatter(X, y, alpha=0.5, label="Data")
    plt.plot(X_line, y_line, color="red", linewidth=2, label="Poly(deg=2) fit")
    plt.xlabel("X")
    plt.ylabel("y")
    plt.title("Polynomial Regression (from scratch)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("02_Polynomial_Regression/poly_scratch.png", dpi=150)
    plt.show()
