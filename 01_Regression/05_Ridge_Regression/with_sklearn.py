"""
Ridge Regression (L2 Regularization) — With scikit-learn

sklearn.linear_model.Ridge를 사용한 릿지 회귀.

References:
    - Hoerl & Kennard (1970)
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import Ridge, RidgeCV
from sklearn.metrics import r2_score


# --- Demo ---
if __name__ == "__main__":
    np.random.seed(42)

    # 다중공선성이 있는 데이터
    n_samples = 100
    X1 = np.random.randn(n_samples)
    X2 = X1 + np.random.randn(n_samples) * 0.1
    X3 = np.random.randn(n_samples)
    X = np.column_stack([X1, X2, X3])
    y = 2 * X1 + 3 * X3 + np.random.randn(n_samples) * 0.5

    # Cross-validation으로 최적 alpha 선택
    ridge_cv = RidgeCV(alphas=np.logspace(-3, 3, 50))
    ridge_cv.fit(X, y)
    print(f"Best alpha: {ridge_cv.alpha_:.4f}")
    print(f"R²:         {r2_score(y, ridge_cv.predict(X)):.4f}")
    print(f"Coefficients: {ridge_cv.coef_}")

    # Coefficient path
    alphas = np.logspace(-3, 3, 50)
    coefs = []
    for alpha in alphas:
        model = Ridge(alpha=alpha)
        model.fit(X, y)
        coefs.append(model.coef_.copy())

    coefs = np.array(coefs)

    plt.figure(figsize=(10, 6))
    for i in range(X.shape[1]):
        plt.plot(alphas, coefs[:, i], label=f"Feature {i}")
    plt.xscale("log")
    plt.xlabel("Alpha (λ)")
    plt.ylabel("Coefficient value")
    plt.title("Ridge Regression — Coefficient paths (scikit-learn)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("05_Ridge_Regression/ridge_sklearn.png", dpi=150)
    plt.show()
