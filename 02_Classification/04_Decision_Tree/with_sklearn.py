"""
Decision Tree (CART) — With scikit-learn

sklearn.tree.DecisionTreeClassifier를 사용한 결정 트리 구현.

References:
    - Breiman, L. et al. (1984). Classification and Regression Trees.
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.tree import DecisionTreeClassifier
from sklearn.metrics import accuracy_score


# --- Demo ---
if __name__ == "__main__":
    np.random.seed(42)

    # XOR-like 데이터
    n = 100
    X0 = np.random.randn(n, 2) * 0.7 + np.array([1, 1])
    X1 = np.random.randn(n, 2) * 0.7 + np.array([-1, -1])
    X2 = np.random.randn(n, 2) * 0.7 + np.array([1, -1])
    X3 = np.random.randn(n, 2) * 0.7 + np.array([-1, 1])
    X = np.vstack([X0, X1, X2, X3])
    y = np.array([0] * n + [0] * n + [1] * n + [1] * n)

    model = DecisionTreeClassifier(max_depth=5, random_state=42)
    model.fit(X, y)

    y_pred = model.predict(X)
    acc = accuracy_score(y, y_pred)
    print(f"Accuracy: {acc:.4f}")
    print(f"Tree depth: {model.get_depth()}")
    print(f"Number of leaves: {model.get_n_leaves()}")

    # 결정 경계 시각화
    h = 0.1
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    plt.figure(figsize=(8, 6))
    plt.contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.RdYlBu)
    plt.scatter(X[y == 0][:, 0], X[y == 0][:, 1], alpha=0.6, label="Class 0")
    plt.scatter(X[y == 1][:, 0], X[y == 1][:, 1], alpha=0.6, label="Class 1")
    plt.title("Decision Tree Classification (scikit-learn)")
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.legend()
    plt.tight_layout()
    plt.savefig("02_Classification/04_Decision_Tree/dt_sklearn.png", dpi=150)
    plt.show()
