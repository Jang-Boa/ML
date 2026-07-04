"""
Polynomial Regression — With scikit-learn

sklearn.preprocessing.PolynomialFeatures + LinearRegression을 사용한 다항 회귀.

References:
    - Gergonne (1815)
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.preprocessing import PolynomialFeatures
from sklearn.pipeline import make_pipeline
from sklearn.metrics import r2_score


# --- Demo ---
if __name__ == "__main__":
    np.random.seed(42)

    # 데이터 생성: y = 0.5x² - 2x + 1 + noise
    X = np.sort(4 * np.random.rand(80) - 2).reshape(-1, 1)
    y = 0.5 * X.squeeze() ** 2 - 2 * X.squeeze() + 1 + np.random.randn(80) * 0.5

    for degree in [1, 2, 5]:
        model = make_pipeline(PolynomialFeatures(degree), LinearRegression())
        model.fit(X, y)
        y_pred = model.predict(X)
        print(f"Degree {degree} — R²: {r2_score(y, y_pred):.4f}")

    # 시각화 (degree=2)
    model = make_pipeline(PolynomialFeatures(2), LinearRegression())
    model.fit(X, y)

    X_line = np.linspace(-2, 2, 200).reshape(-1, 1)
    y_line = model.predict(X_line)

    plt.scatter(X, y, alpha=0.5, label="Data")
    plt.plot(X_line, y_line, color="red", linewidth=2, label="Poly(deg=2) fit")
    plt.xlabel("X")
    plt.ylabel("y")
    plt.title("Polynomial Regression (scikit-learn)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("02_Polynomial_Regression/poly_sklearn.png", dpi=150)
    plt.show()
