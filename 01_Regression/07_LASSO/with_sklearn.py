"""
LASSO (L1 Regularization) — With scikit-learn

sklearn.linear_model.Lasso를 사용한 LASSO 회귀.

References:
    - Tibshirani (1996)
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import Lasso, LassoCV
from sklearn.metrics import r2_score


# --- Demo ---
if __name__ == "__main__":
    np.random.seed(42)

    # 희소(sparse) 데이터
    n_samples = 100
    X = np.random.randn(n_samples, 10)
    true_weights = np.array([3, 0, 0, -2, 0, 0, 0, 1.5, 0, 0])
    y = X @ true_weights + np.random.randn(n_samples) * 0.5

    # Cross-validation으로 최적 alpha 선택
    lasso_cv = LassoCV(alphas=np.logspace(-3, 1, 50), cv=5, random_state=42)
    lasso_cv.fit(X, y)
    print(f"Best alpha: {lasso_cv.alpha_:.4f}")
    print(f"True weights:      {true_weights}")
    print(f"Estimated weights: {np.round(lasso_cv.coef_, 3)}")
    print(f"R²: {r2_score(y, lasso_cv.predict(X)):.4f}")
    print(f"Non-zero coefficients: {np.sum(lasso_cv.coef_ != 0)}")

    # Coefficient path
    alphas = np.logspace(-3, 1, 50)
    coefs = []
    for alpha in alphas:
        model = Lasso(alpha=alpha)
        model.fit(X, y)
        coefs.append(model.coef_.copy())

    coefs = np.array(coefs)

    plt.figure(figsize=(10, 6))
    for i in range(10):
        plt.plot(alphas, coefs[:, i], label=f"Feature {i}")
    plt.xscale("log")
    plt.xlabel("Alpha (λ)")
    plt.ylabel("Coefficient value")
    plt.title("LASSO — Coefficient paths (scikit-learn)")
    plt.legend(fontsize=8)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("07_LASSO/lasso_sklearn.png", dpi=150)
    plt.show()
