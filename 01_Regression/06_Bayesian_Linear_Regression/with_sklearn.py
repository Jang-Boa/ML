"""
Bayesian Linear Regression — With scikit-learn

sklearn.linear_model.BayesianRidge를 사용한 베이지안 회귀.

References:
    - Lindley & Smith (1972)
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import BayesianRidge


# --- Demo ---
if __name__ == "__main__":
    np.random.seed(42)

    # 데이터 생성
    X = np.sort(2 * np.random.rand(30) - 1).reshape(-1, 1)
    y = 2 * X.squeeze() + 1 + np.random.randn(30) * 0.3

    model = BayesianRidge()
    model.fit(X, y)

    print(f"Intercept: {model.intercept_:.4f}")
    print(f"Weight:    {model.coef_[0]:.4f}")
    print(f"Alpha (precision of weights): {model.alpha_:.4f}")
    print(f"Lambda (precision of noise):  {model.lambda_:.4f}")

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
    plt.title("Bayesian Linear Regression (scikit-learn)")
    plt.legend()
    plt.tight_layout()
    plt.savefig("06_Bayesian_Linear_Regression/bayesian_sklearn.png", dpi=150)
    plt.show()
