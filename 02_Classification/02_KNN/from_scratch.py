"""
K-Nearest Neighbors (KNN) — From Scratch

거리 기반 비모수적 분류 알고리즘을 NumPy만 사용하여 구현합니다.
가장 가까운 K개의 이웃 클래스로 다수결 투표.

References:
    - Fix, E. & Hodges, J. L. (1951)
"""

import numpy as np
import matplotlib.pyplot as plt
from collections import Counter


class KNNClassifier:
    """K-Nearest Neighbors 분류기."""

    def __init__(self, k: int = 5):
        self.k = k
        self.X_train = None
        self.y_train = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "KNNClassifier":
        self.X_train = X
        self.y_train = y
        return self

    def _euclidean_distance(self, x1: np.ndarray, x2: np.ndarray) -> float:
        return np.sqrt(np.sum((x1 - x2) ** 2))

    def _predict_single(self, x: np.ndarray) -> int:
        # 모든 훈련 데이터와의 거리 계산
        distances = np.array([self._euclidean_distance(x, x_train)
                              for x_train in self.X_train])
        # 가장 가까운 k개의 인덱스
        k_indices = np.argsort(distances)[:self.k]
        k_labels = self.y_train[k_indices]
        # 다수결 투표
        most_common = Counter(k_labels).most_common(1)
        return most_common[0][0]

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.array([self._predict_single(x) for x in X])

    def accuracy(self, X: np.ndarray, y: np.ndarray) -> float:
        return np.mean(self.predict(X) == y)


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

    model = KNNClassifier(k=5)
    model.fit(X, y)

    y_pred = model.predict(X)
    acc = model.accuracy(X, y)
    print(f"K = {model.k}")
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
    plt.title(f"KNN Classification (K={model.k}, from scratch)")
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.legend()
    plt.tight_layout()
    plt.savefig("02_Classification/02_KNN/knn_scratch.png", dpi=150)
    plt.show()
