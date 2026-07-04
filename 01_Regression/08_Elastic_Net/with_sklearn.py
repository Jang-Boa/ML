"""
Elastic Net (L1 + L2 Regularization) — With scikit-learn

sklearn.linear_model.ElasticNet을 사용한 Elastic Net 회귀.

References:
    - Zou & Hastie (2005)
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.linear_model import ElasticNet, ElasticNetCV
from sklearn.metrics import r2_score


# --- Demo ---
if __name__ == "__main__":
    np.random.seed(42)

    # 상관된 특성 + 희소 구조
    n_samples = 100
    X1 = np.random.randn(n_samples)
    X2 = X1 + np.random.randn(n_samples) * 0.1
    X3 = np.random.randn(n_samples)
    X_rest = np.random.randn(n_samples, 7)
    X = np.column_stack([X1, X2, X3, X_rest])

    y = 2 * X1 + 2 * X2 + 3 * X3 + np.random.randn(n_samples) * 0.5

    # Cross-validation으로 최적 파라미터 선택
    en_cv = ElasticNetCV(
        l1_ratio=[0.1, 0.3, 0.5, 0.7, 0.9],
        alphas=np.logspace(-3, 1, 50),
        cv=5, random_state=42,
    )
    en_cv.fit(X, y)
    print(f"Best alpha:    {en_cv.alpha_:.4f}")
    print(f"Best l1_ratio: {en_cv.l1_ratio_:.2f}")
    print(f"Weights: {np.round(en_cv.coef_, 3)}")
    print(f"R²: {r2_score(y, en_cv.predict(X)):.4f}")

    # l1_ratio에 따른 계수 변화 시각화
    ratios = np.linspace(0.01, 0.99, 50)
    coefs = []
    for r in ratios:
        m = ElasticNet(alpha=0.1, l1_ratio=r)
        m.fit(X, y)
        coefs.append(m.coef_.copy())

    coefs = np.array(coefs)

    plt.figure(figsize=(10, 6))
    for i in range(3):
        plt.plot(ratios, coefs[:, i], label=f"Feature {i}", linewidth=2)
    for i in range(3, 10):
        plt.plot(ratios, coefs[:, i], alpha=0.4, linestyle="--")
    plt.xlabel("L1 Ratio")
    plt.ylabel("Coefficient value")
    plt.title("Elastic Net — Coefficients vs L1 Ratio (scikit-learn)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("08_Elastic_Net/elasticnet_sklearn.png", dpi=150)
    plt.show()
