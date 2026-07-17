"""
Support Vector Machine (SVM) — From Scratch

마진을 최대화하는 선형 SVM을 경사하강법으로 구현합니다 (Hinge Loss).
NumPy만 사용.

References:
    - Vapnik, V. & Cortes, C. (1995)
"""

import numpy as np
import matplotlib.pyplot as plt


class SVM:
    """선형 SVM (Hinge Loss + L2 정규화)."""

    def __init__(self, lr: float = 0.001, lambda_param: float = 0.01,
                 n_iters: int = 1000):
        self.lr = lr
        self.lambda_param = lambda_param
        self.n_iters = n_iters
        self.w = None
        self.b = None

    def fit(self, X: np.ndarray, y: np.ndarray) -> "SVM":
        # 레이블을 {-1, +1}로 변환
        y_ = np.where(y <= 0, -1, 1)
        n_samples, n_features = X.shape

        self.w = np.zeros(n_features)
        self.b = 0

        for _ in range(self.n_iters):
            for idx in range(n_samples):
                # 조건: y_i * (w·x_i + b) >= 1
                condition = y_[idx] * (np.dot(X[idx], self.w) + self.b) >= 1
                if condition:
                    # 올바르게 분류 → 정규화 항만 업데이트
                    self.w -= self.lr * (2 * self.lambda_param * self.w)
                else:
                    # 잘못 분류 → hinge loss 그래디언트 반영
                    self.w -= self.lr * (
                        2 * self.lambda_param * self.w - y_[idx] * X[idx]
                    )
                    self.b -= self.lr * (-y_[idx])
        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        linear_output = np.dot(X, self.w) + self.b
        return np.where(np.sign(linear_output) == -1, 0, 1)

    def accuracy(self, X: np.ndarray, y: np.ndarray) -> float:
        return np.mean(self.predict(X) == y)


# --- Demo ---
if __name__ == "__main__":
    np.random.seed(42)

    # 2클래스 선형 분리 가능 데이터
    n = 100
    X0 = np.random.randn(n, 2) + np.array([2, 2])
    X1 = np.random.randn(n, 2) + np.array([-2, -2])
    X = np.vstack([X0, X1])
    y = np.array([0] * n + [1] * n)

    model = SVM(lr=0.001, lambda_param=0.01, n_iters=1000)
    model.fit(X, y)

    acc = model.accuracy(X, y)
    print(f"Accuracy: {acc:.4f}")
    print(f"Weights: {model.w}")
    print(f"Bias:    {model.b:.4f}")

    # 결정 경계 시각화
    fig, ax = plt.subplots(figsize=(8, 6))
    ax.scatter(X0[:, 0], X0[:, 1], alpha=0.6, label="Class 0")
    ax.scatter(X1[:, 0], X1[:, 1], alpha=0.6, label="Class 1")

    # 결정 경계: w·x + b = 0
    x_line = np.linspace(-5, 5, 100)
    if model.w[1] != 0:
        y_line = -(model.w[0] * x_line + model.b) / model.w[1]
        y_margin_pos = -(model.w[0] * x_line + model.b - 1) / model.w[1]
        y_margin_neg = -(model.w[0] * x_line + model.b + 1) / model.w[1]
        ax.plot(x_line, y_line, 'k-', linewidth=2, label="Decision boundary")
        ax.plot(x_line, y_margin_pos, 'k--', alpha=0.5, label="Margin")
        ax.plot(x_line, y_margin_neg, 'k--', alpha=0.5)

    ax.set_xlim(-5, 5)
    ax.set_ylim(-5, 5)
    ax.set_title("SVM Classification (from scratch)")
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.legend()
    plt.tight_layout()
    plt.savefig("02_Classification/05_SVM/svm_scratch.png", dpi=150)
    plt.show()
