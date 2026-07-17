"""
Random Forest — With scikit-learn

sklearn.ensemble.RandomForestClassifier를 사용한 Random Forest 구현.

References:
    - Breiman, L. (2001). "Random Forests."
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import accuracy_score


# --- Demo ---
if __name__ == "__main__":
    np.random.seed(42)

    # 초승달(moon) 모양 데이터
    n = 150
    theta = np.linspace(0, np.pi, n)
    X0 = np.column_stack([np.cos(theta), np.sin(theta)]) + \
        np.random.randn(n, 2) * 0.15
    X1 = np.column_stack([1 - np.cos(theta), 1 - np.sin(theta) - 0.5]) + \
        np.random.randn(n, 2) * 0.15
    X = np.vstack([X0, X1])
    y = np.array([0] * n + [1] * n)

    model = RandomForestClassifier(n_estimators=100, max_depth=5,
                                   random_state=42)
    model.fit(X, y)

    y_pred = model.predict(X)
    acc = accuracy_score(y, y_pred)
    print(f"n_estimators: {model.n_estimators}")
    print(f"Accuracy: {acc:.4f}")
    print(f"Feature importances: {model.feature_importances_}")

    # 결정 경계 시각화
    h = 0.05
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    plt.figure(figsize=(8, 6))
    plt.contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.RdYlBu)
    plt.scatter(X0[:, 0], X0[:, 1], alpha=0.6, label="Class 0")
    plt.scatter(X1[:, 0], X1[:, 1], alpha=0.6, label="Class 1")
    plt.title("Random Forest (n_trees=100, scikit-learn)")
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.legend()
    plt.tight_layout()
    plt.savefig("02_Classification/07_Random_Forest/rf_sklearn.png", dpi=150)
    plt.show()
