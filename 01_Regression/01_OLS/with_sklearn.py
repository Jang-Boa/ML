"""
Ordinary Least Squares (OLS) Regression — With scikit-learn

sklearn.linear_model.LinearRegression을 사용한 OLS 구현.

References:
    - Legendre (1805), Gauss (1809)
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import LinearRegression
from sklearn.metrics import r2_score


# --- Demo ---
if __name__ == "__main__":
    np.random.seed(42)

    # 데이터 생성: y = 3x + 7 + noise
    X = 2 * np.random.rand(100, 1)
    y = 3 * X.squeeze() + 7 + np.random.randn(100) * 0.5

    model = LinearRegression()
    model.fit(X, y)

    y_pred = model.predict(X)

    print(f"Intercept: {model.intercept_:.4f} (expected ~7)")
    print(f"Weight:    {model.coef_[0]:.4f} (expected ~3)")
    print(f"R²:        {r2_score(y, y_pred):.4f}")

    # 시각화
    X_line = np.linspace(0, 2, 100).reshape(-1, 1)
    y_line = model.predict(X_line)

    plt.scatter(X, y, alpha=0.5, label="Data")
    plt.plot(X_line, y_line, color="red", linewidth=2, label="sklearn OLS fit")
    plt.xlabel("X")
    plt.ylabel("y")
    plt.title("OLS Regression (scikit-learn)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("01_OLS/ols_sklearn.png", dpi=150)
    plt.show()
