"""
K-Nearest Neighbors (KNN) — With scikit-learn

sklearn.neighbors.KNeighborsClassifier를 사용한 KNN 구현.

References:
    - Fix, E. & Hodges, J. L. (1951)
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.neighbors import KNeighborsClassifier
from sklearn.metrics import accuracy_score


# --- Demo ---
if __name__ == "__main__":
    np.random.seed(42)

    # 3클래스 2D 데이터 생성
    n = 80
    X0 = np.random.randn(n, 2) + np.array([0, 3])
    X1 = np.random.randn(n, 2) + np.array([-3, -1])
    X2 = np.random.randn(n, 2) + np.array([3, -1])
    X = np.vstack([X0, X1, X2])
    y = np.array([0] * n + [1] * n + [2] * n)

    model = KNeighborsClassifier(n_neighbors=5)
    model.fit(X, y)

    y_pred = model.predict(X)
    acc = accuracy_score(y, y_pred)
    print(f"K = 5")
    print(f"Accuracy: {acc:.4f}")

    # 결정 경계 시각화
    h = 0.3
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
    Z = Z.reshape(xx.shape)

    plt.figure(figsize=(8, 6))
    plt.contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.RdYlBu)
    plt.scatter(X0[:, 0], X0[:, 1], alpha=0.6, label="Class 0")
    plt.scatter(X1[:, 0], X1[:, 1], alpha=0.6, label="Class 1")
    plt.scatter(X2[:, 0], X2[:, 1], alpha=0.6, label="Class 2")
    plt.title("KNN Classification (K=5, scikit-learn)")
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.legend()
    plt.tight_layout()
    plt.savefig("02_Classification/02_KNN/knn_sklearn.png", dpi=150)
    plt.show()
