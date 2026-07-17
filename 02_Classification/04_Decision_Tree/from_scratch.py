"""
Decision Tree (CART) — From Scratch

Classification and Regression Tree를 NumPy만 사용하여 구현합니다.
Gini 불순도를 기준으로 재귀적으로 이진 분할.

References:
    - Breiman, L. et al. (1984). Classification and Regression Trees.
"""

import numpy as np
import matplotlib.pyplot as plt


class Node:
    """결정 트리의 노드."""

    def __init__(self, feature=None, threshold=None, left=None, right=None,
                 value=None):
        self.feature = feature      # 분할 특성 인덱스
        self.threshold = threshold  # 분할 임계값
        self.left = left            # 왼쪽 자식 (<=)
        self.right = right          # 오른쪽 자식 (>)
        self.value = value          # 리프 노드의 클래스 (다수결)


class DecisionTreeClassifier:
    """CART 기반 결정 트리 분류기."""

    def __init__(self, max_depth: int = 10, min_samples_split: int = 2):
        self.max_depth = max_depth
        self.min_samples_split = min_samples_split
        self.root = None

    def _gini(self, y: np.ndarray) -> float:
        """Gini 불순도: 1 - sum(p_k^2)"""
        if len(y) == 0:
            return 0
        classes, counts = np.unique(y, return_counts=True)
        probs = counts / len(y)
        return 1 - np.sum(probs ** 2)

    def _best_split(self, X: np.ndarray, y: np.ndarray):
        """모든 특성과 임계값에 대해 최적 분할을 찾는다."""
        best_gain = -1
        best_feature, best_threshold = None, None
        parent_gini = self._gini(y)
        n = len(y)

        for feature in range(X.shape[1]):
            thresholds = np.unique(X[:, feature])
            for threshold in thresholds:
                left_mask = X[:, feature] <= threshold
                right_mask = ~left_mask

                if np.sum(left_mask) == 0 or np.sum(right_mask) == 0:
                    continue

                # 가중 평균 Gini
                gini_left = self._gini(y[left_mask])
                gini_right = self._gini(y[right_mask])
                weighted_gini = (np.sum(left_mask) * gini_left +
                                 np.sum(right_mask) * gini_right) / n

                gain = parent_gini - weighted_gini
                if gain > best_gain:
                    best_gain = gain
                    best_feature = feature
                    best_threshold = threshold

        return best_feature, best_threshold

    def _build_tree(self, X: np.ndarray, y: np.ndarray, depth: int) -> Node:
        # 종료 조건: 순수 노드, 최대 깊이, 최소 샘플
        if (len(np.unique(y)) == 1 or depth >= self.max_depth or
                len(y) < self.min_samples_split):
            leaf_value = np.bincount(y.astype(int)).argmax()
            return Node(value=leaf_value)

        feature, threshold = self._best_split(X, y)
        if feature is None:
            leaf_value = np.bincount(y.astype(int)).argmax()
            return Node(value=leaf_value)

        left_mask = X[:, feature] <= threshold
        left = self._build_tree(X[left_mask], y[left_mask], depth + 1)
        right = self._build_tree(X[~left_mask], y[~left_mask], depth + 1)

        return Node(feature=feature, threshold=threshold,
                    left=left, right=right)

    def fit(self, X: np.ndarray, y: np.ndarray) -> "DecisionTreeClassifier":
        self.root = self._build_tree(X, y, depth=0)
        return self

    def _predict_single(self, x: np.ndarray, node: Node) -> int:
        if node.value is not None:
            return node.value
        if x[node.feature] <= node.threshold:
            return self._predict_single(x, node.left)
        return self._predict_single(x, node.right)

    def predict(self, X: np.ndarray) -> np.ndarray:
        return np.array([self._predict_single(x, self.root) for x in X])

    def accuracy(self, X: np.ndarray, y: np.ndarray) -> float:
        return np.mean(self.predict(X) == y)


# --- Demo ---
if __name__ == "__main__":
    np.random.seed(42)

    # XOR-like 데이터 (비선형 분류)
    n = 100
    X0 = np.random.randn(n, 2) * 0.7 + np.array([1, 1])
    X1 = np.random.randn(n, 2) * 0.7 + np.array([-1, -1])
    X2 = np.random.randn(n, 2) * 0.7 + np.array([1, -1])
    X3 = np.random.randn(n, 2) * 0.7 + np.array([-1, 1])
    X = np.vstack([X0, X1, X2, X3])
    y = np.array([0] * n + [0] * n + [1] * n + [1] * n)

    model = DecisionTreeClassifier(max_depth=5)
    model.fit(X, y)

    acc = model.accuracy(X, y)
    print(f"Accuracy: {acc:.4f}")
    print(f"Max depth: {model.max_depth}")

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
    plt.title("Decision Tree Classification (from scratch)")
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.legend()
    plt.tight_layout()
    plt.savefig("02_Classification/04_Decision_Tree/dt_scratch.png", dpi=150)
    plt.show()
