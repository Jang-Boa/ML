"""
AdaBoost — With scikit-learn

sklearn.ensemble.AdaBoostClassifier를 사용한 AdaBoost 구현.

References:
    - Freund, Y. & Schapire, R. E. (1997)
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import AdaBoostClassifier
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score


# --- Demo ---
if __name__ == "__main__":
    np.random.seed(42)

    # 비선형 데이터 (원형 분포)
    n = 200
    r1 = np.random.randn(n) * 0.3 + 1.5
    theta1 = np.random.uniform(0, 2 * np.pi, n)
    X0 = np.column_stack([r1 * np.cos(theta1), r1 * np.sin(theta1)])

    r2 = np.random.randn(n) * 0.3 + 3.0
    theta2 = np.random.uniform(0, 2 * np.pi, n)
    X1 = np.column_stack([r2 * np.cos(theta2), r2 * np.sin(theta2)])

    X = np.vstack([X0, X1])
    y = np.array([0] * n + [1] * n)

    model = AdaBoostClassifier(
        estimator=DecisionTreeClassifier(max_depth=1),
        n_estimators=50,
        random_state=42,
    )
    model.fit(X, y)

    y_pred = model.predict(X)
    acc = accuracy_score(y, y_pred)
    print(f"n_estimators: {model.n_estimators}")
    print(f"Accuracy: {acc:.4f}")

    # 결정 경계 시각화
    h = 0.15
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    plt.figure(figsize=(8, 6))
    plt.contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.RdYlBu)
    plt.scatter(X0[:, 0], X0[:, 1], alpha=0.6, label="Class 0 (inner)")
    plt.scatter(X1[:, 0], X1[:, 1], alpha=0.6, label="Class 1 (outer)")
    plt.title("AdaBoost (n_estimators=50, scikit-learn)")
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.legend()
    plt.tight_layout()
    plt.savefig("02_Classification/06_AdaBoost/adaboost_sklearn.png", dpi=150)
    plt.show()
