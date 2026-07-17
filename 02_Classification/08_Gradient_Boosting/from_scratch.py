"""
Gradient Boosting — From Scratch

경사 부스팅 분류기를 NumPy만 사용하여 구현합니다.
각 단계에서 잔차(pseudo-residuals)에 대해 회귀 트리를 학습.

References:
    - Friedman, J. H. (2001). "Greedy Function Approximation: A Gradient Boosting Machine."
    - Chen, T. & Guestrin, C. (2016). "XGBoost: A Scalable Tree Boosting System."
"""

import numpy as np
import matplotlib.pyplot as plt


class SimpleRegressionTree:
    """간단한 회귀 트리 (Gradient Boosting 내부용)."""

    def __init__(self, max_depth=3):
        self.max_depth = max_depth
        self.tree = None

    def _mse(self, y):
        if len(y) == 0:
            return 0
        return np.var(y) * len(y)

    def _best_split(self, X, y):
        best_gain, best_feat, best_thresh = -1, None, None
        parent_mse = self._mse(y)

        for feat in range(X.shape[1]):
            thresholds = np.unique(X[:, feat])
            for thresh in thresholds:
                left_mask = X[:, feat] <= thresh
                if np.sum(left_mask) == 0 or np.sum(~left_mask) == 0:
                    continue
                gain = parent_mse - self._mse(y[left_mask]) - \
                    self._mse(y[~left_mask])
                if gain > best_gain:
                    best_gain = gain
                    best_feat = feat
                    best_thresh = thresh
        return best_feat, best_thresh

    def _build(self, X, y, depth):
        if depth >= self.max_depth or len(y) < 2:
            return float(np.mean(y))

        feat, thresh = self._best_split(X, y)
        if feat is None:
            return float(np.mean(y))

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


class GradientBoostingClassifier:
    """이진 분류를 위한 Gradient Boosting (log loss 사용)."""

    def __init__(self, n_estimators: int = 100, learning_rate: float = 0.1,
                 max_depth: int = 3):
        self.n_estimators = n_estimators
        self.learning_rate = learning_rate
        self.max_depth = max_depth
        self.trees = []
        self.init_pred = None

    def _sigmoid(self, z):
        return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

    def fit(self, X: np.ndarray, y: np.ndarray) -> "GradientBoostingClassifier":
        # 초기 예측: log(p/(1-p)) where p = mean(y)
        p = np.mean(y)
        self.init_pred = np.log(p / (1 - p + 1e-10) + 1e-10)
        F = np.full(X.shape[0], self.init_pred)

        self.trees = []
        for _ in range(self.n_estimators):
            # Pseudo-residuals: y - sigmoid(F)
            probs = self._sigmoid(F)
            residuals = y - probs

            # 잔차에 대한 회귀 트리 학습
            tree = SimpleRegressionTree(max_depth=self.max_depth)
            tree.fit(X, residuals)
            self.trees.append(tree)

            # 모델 업데이트
            F += self.learning_rate * tree.predict(X)

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        F = np.full(X.shape[0], self.init_pred)
        for tree in self.trees:
            F += self.learning_rate * tree.predict(X)
        return self._sigmoid(F)

    def predict(self, X: np.ndarray) -> np.ndarray:
        probs = self.predict_proba(X)
        return (probs >= 0.5).astype(int)

    def accuracy(self, X: np.ndarray, y: np.ndarray) -> float:
        return np.mean(self.predict(X) == y)


# --- Demo ---
if __name__ == "__main__":
    np.random.seed(42)

    # 나선형(spiral) 데이터
    n = 150
    t = np.linspace(0, 2 * np.pi, n)
    X0 = np.column_stack([t * np.cos(t), t * np.sin(t)]) * 0.3 + \
        np.random.randn(n, 2) * 0.2
    X1 = np.column_stack([t * np.cos(t + np.pi), t * np.sin(t + np.pi)]) \
        * 0.3 + np.random.randn(n, 2) * 0.2
    X = np.vstack([X0, X1])
    y = np.array([0] * n + [1] * n)

    model = GradientBoostingClassifier(
        n_estimators=100, learning_rate=0.1, max_depth=3
    )
    model.fit(X, y)

    acc = model.accuracy(X, y)
    print(f"n_estimators: {model.n_estimators}")
    print(f"learning_rate: {model.learning_rate}")
    print(f"Accuracy: {acc:.4f}")

    # 결정 경계 시각화
    h = 0.1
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
    plt.title("Gradient Boosting (from scratch)")
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.legend()
    plt.tight_layout()
    plt.savefig("02_Classification/08_Gradient_Boosting/gb_scratch.png",
                dpi=150)
    plt.show()
