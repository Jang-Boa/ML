"""
Random Forest — From Scratch

배깅(Bootstrap Aggregating) + 무작위 특성 선택으로 결정 트리 앙상블을 구현합니다.
NumPy만 사용.

References:
    - Breiman, L. (2001). "Random Forests."
"""

import numpy as np
import matplotlib.pyplot as plt
from collections import Counter


class SimpleTree:
    """간단한 결정 트리 (Random Forest 내부용)."""

    def __init__(self, max_depth=5, max_features=None):
        self.max_depth = max_depth
        self.max_features = max_features
        self.tree = None

    def _gini(self, y):
        if len(y) == 0:
            return 0
        _, counts = np.unique(y, return_counts=True)
        probs = counts / len(y)
        return 1 - np.sum(probs ** 2)

    def _best_split(self, X, y):
        n_samples, n_features = X.shape
        if self.max_features:
            feature_indices = np.random.choice(
                n_features, self.max_features, replace=False
            )
        else:
            feature_indices = range(n_features)

        best_gain, best_feat, best_thresh = -1, None, None
        parent_gini = self._gini(y)

        for feat in feature_indices:
            thresholds = np.unique(X[:, feat])
            for thresh in thresholds:
                left_mask = X[:, feat] <= thresh
                if np.sum(left_mask) == 0 or np.sum(~left_mask) == 0:
                    continue
                weighted = (np.sum(left_mask) * self._gini(y[left_mask]) +
                            np.sum(~left_mask) * self._gini(y[~left_mask])
                            ) / n_samples
                gain = parent_gini - weighted
                if gain > best_gain:
                    best_gain = gain
                    best_feat = feat
                    best_thresh = thresh

        return best_feat, best_thresh

    def _build(self, X, y, depth):
        if (len(np.unique(y)) == 1 or depth >= self.max_depth or
                len(y) < 2):
            return int(np.bincount(y.astype(int)).argmax())

        feat, thresh = self._best_split(X, y)
        if feat is None:
            return int(np.bincount(y.astype(int)).argmax())

        left_mask = X[:, feat] <= thresh
        return {
            'feature': feat, 'threshold': thresh,
            'left': self._build(X[left_mask], y[left_mask], depth + 1),
            'right': self._build(X[~left_mask], y[~left_mask], depth + 1),
        }

    def fit(self, X, y):
        self.tree = self._build(X, y, 0)
        return self

    def _predict_one(self, x, node):
        if not isinstance(node, dict):
            return node
        if x[node['feature']] <= node['threshold']:
            return self._predict_one(x, node['left'])
        return self._predict_one(x, node['right'])

    def predict(self, X):
        return np.array([self._predict_one(x, self.tree) for x in X])


class RandomForestClassifier:
    """Random Forest 분류기."""

    def __init__(self, n_estimators: int = 100, max_depth: int = 5,
                 max_features: str = "sqrt"):
        self.n_estimators = n_estimators
        self.max_depth = max_depth
        self.max_features = max_features
        self.trees = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "RandomForestClassifier":
        n_samples, n_features = X.shape
        if self.max_features == "sqrt":
            mf = int(np.sqrt(n_features))
        else:
            mf = n_features
        mf = max(1, mf)

        self.trees = []
        for _ in range(self.n_estimators):
            # 부트스트랩 샘플링
            indices = np.random.choice(n_samples, n_samples, replace=True)
            X_boot, y_boot = X[indices], y[indices]

            tree = SimpleTree(max_depth=self.max_depth, max_features=mf)
            tree.fit(X_boot, y_boot)
            self.trees.append(tree)
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        # 각 트리의 예측을 모아 다수결 투표
        all_preds = np.array([tree.predict(X) for tree in self.trees])
        # 열 방향(각 샘플)으로 다수결
        return np.array([Counter(all_preds[:, i]).most_common(1)[0][0]
                         for i in range(X.shape[0])])

    def accuracy(self, X: np.ndarray, y: np.ndarray) -> float:
        return np.mean(self.predict(X) == y)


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

    model = RandomForestClassifier(n_estimators=100, max_depth=5)
    model.fit(X, y)

    acc = model.accuracy(X, y)
    print(f"n_estimators: {model.n_estimators}")
    print(f"Accuracy: {acc:.4f}")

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
    plt.title(f"Random Forest (n_trees={model.n_estimators}, from scratch)")
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.legend()
    plt.tight_layout()
    plt.savefig("02_Classification/07_Random_Forest/rf_scratch.png", dpi=150)
    plt.show()
