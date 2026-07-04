"""
Logistic Regression — From Scratch

경사하강법(Gradient Descent)을 사용한 로지스틱 회귀 구현.
이진 분류를 위해 시그모이드 함수와 Binary Cross-Entropy 손실을 사용합니다.

References:
    - Berkson (1944), Cox (1958)
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.model_selection import train_test_split


class LogisticRegression:
    """경사하강법 기반 로지스틱 회귀."""

    def __init__(self, lr: float = 0.1, n_iters: int = 1000):
        self.lr = lr
        self.n_iters = n_iters
        self.weights = None
        self.bias = None
        self.losses = []

    @staticmethod
    def _sigmoid(z: np.ndarray) -> np.ndarray:
        return 1 / (1 + np.exp(-np.clip(z, -500, 500)))

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LogisticRegression":
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = 0.0
        self.losses = []

        for _ in range(self.n_iters):
            z = X @ self.weights + self.bias
            y_hat = self._sigmoid(z)

            # Binary Cross-Entropy Loss
            eps = 1e-15
            loss = -np.mean(y * np.log(y_hat + eps) + (1 - y) * np.log(1 - y_hat + eps))
            self.losses.append(loss)

            # Gradients
            dw = (1 / n_samples) * (X.T @ (y_hat - y))
            db = (1 / n_samples) * np.sum(y_hat - y)

            self.weights -= self.lr * dw
            self.bias -= self.lr * db

        return self

    def predict_proba(self, X: np.ndarray) -> np.ndarray:
        return self._sigmoid(X @ self.weights + self.bias)

    def predict(self, X: np.ndarray, threshold: float = 0.5) -> np.ndarray:
        return (self.predict_proba(X) >= threshold).astype(int)

    def accuracy(self, X: np.ndarray, y: np.ndarray) -> float:
        return np.mean(self.predict(X) == y)


# --- Demo ---
if __name__ == "__main__":
    np.random.seed(42)

    X, y = make_classification(
        n_samples=200, n_features=2, n_redundant=0,
        n_clusters_per_class=1, random_state=42,
    )
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = LogisticRegression(lr=0.1, n_iters=1000)
    model.fit(X_train, y_train)

    print(f"Train Accuracy: {model.accuracy(X_train, y_train):.4f}")
    print(f"Test Accuracy:  {model.accuracy(X_test, y_test):.4f}")

    # 시각화: Decision Boundary
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # 1) Decision boundary
    ax = axes[0]
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200), np.linspace(y_min, y_max, 200))
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)
    ax.contourf(xx, yy, Z, alpha=0.3, cmap="RdBu")
    ax.scatter(X_test[:, 0], X_test[:, 1], c=y_test, cmap="RdBu", edgecolors="k")
    ax.set_title("Decision Boundary (from scratch)")
    ax.set_xlabel("Feature 1")
    ax.set_ylabel("Feature 2")

    # 2) Loss curve
    ax = axes[1]
    ax.plot(model.losses)
    ax.set_title("Training Loss")
    ax.set_xlabel("Iteration")
    ax.set_ylabel("BCE Loss")

    plt.tight_layout()
    plt.savefig("03_Logistic_Regression/logistic_scratch.png", dpi=150)
    plt.show()
