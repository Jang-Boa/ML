"""
Linear Discriminant Analysis (LDA) — From Scratch

Fisher의 선형 판별 분석을 NumPy만 사용하여 구현합니다.
클래스 간 분산을 최대화하고 클래스 내 분산을 최소화하는 투영 방향을 찾습니다.

References:
    - Fisher, R. A. (1936)
"""

import numpy as np
import matplotlib.pyplot as plt


class LDA:
    """Fisher's Linear Discriminant Analysis (이진 및 다중 클래스)."""

    def __init__(self):
        self.w = None           # 투영 벡터(들)
        self.means = None       # 각 클래스의 평균
        self.classes = None     # 클래스 레이블
        self.priors = None      # 각 클래스의 사전 확률

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LDA":
        self.classes = np.unique(y)
        n_features = X.shape[1]
        n_classes = len(self.classes)

        # 전체 평균
        overall_mean = np.mean(X, axis=0)

        # 클래스 내 분산 행렬 S_W, 클래스 간 분산 행렬 S_B
        S_W = np.zeros((n_features, n_features))
        S_B = np.zeros((n_features, n_features))
        self.means = {}
        self.priors = {}

        for c in self.classes:
            X_c = X[y == c]
            n_c = X_c.shape[0]
            mean_c = np.mean(X_c, axis=0)
            self.means[c] = mean_c
            self.priors[c] = n_c / X.shape[0]

            # S_W += sum((x - mean_c)(x - mean_c)^T)
            diff = X_c - mean_c
            S_W += diff.T @ diff

            # S_B += n_c * (mean_c - overall_mean)(mean_c - overall_mean)^T
            mean_diff = (mean_c - overall_mean).reshape(-1, 1)
            S_B += n_c * (mean_diff @ mean_diff.T)

        # S_W^{-1} S_B 의 고유벡터 → 투영 방향
        eigenvalues, eigenvectors = np.linalg.eig(np.linalg.inv(S_W) @ S_B)

        # 실수부만 사용하고 고유값 크기 순으로 정렬
        idx = np.argsort(eigenvalues.real)[::-1]
        self.w = eigenvectors.real[:, idx[:n_classes - 1]]  # 최대 (K-1)개
        return self

    def transform(self, X: np.ndarray) -> np.ndarray:
        return X @ self.w

    def predict(self, X: np.ndarray) -> np.ndarray:
        # 각 클래스의 투영된 평균과의 거리로 분류
        X_proj = self.transform(X)
        projected_means = {c: (self.means[c] @ self.w).flatten()
                           for c in self.classes}

        predictions = []
        for x in X_proj:
            dists = {c: np.sum((x.flatten() - projected_means[c]) ** 2)
                     for c in self.classes}
            predictions.append(min(dists, key=dists.get))
        return np.array(predictions)

    def accuracy(self, X: np.ndarray, y: np.ndarray) -> float:
        return np.mean(self.predict(X) == y)


# --- Demo ---
if __name__ == "__main__":
    np.random.seed(42)

    # 2클래스 2D 데이터 생성
    n = 100
    X0 = np.random.randn(n, 2) + np.array([2, 2])
    X1 = np.random.randn(n, 2) + np.array([-2, -2])
    X = np.vstack([X0, X1])
    y = np.array([0] * n + [1] * n)

    model = LDA()
    model.fit(X, y)

    y_pred = model.predict(X)
    acc = model.accuracy(X, y)
    print(f"Accuracy: {acc:.4f}")
    print(f"Projection vector: {model.w.flatten()}")

    # 시각화
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    # 원본 데이터 + 결정 경계
    axes[0].scatter(X0[:, 0], X0[:, 1], alpha=0.5, label="Class 0")
    axes[0].scatter(X1[:, 0], X1[:, 1], alpha=0.5, label="Class 1")
    axes[0].set_title("LDA Classification (from scratch)")
    axes[0].set_xlabel("x1")
    axes[0].set_ylabel("x2")
    axes[0].legend()

    # 1D 투영
    X_proj = model.transform(X)
    axes[1].hist(X_proj[:n], bins=20, alpha=0.5, label="Class 0")
    axes[1].hist(X_proj[n:], bins=20, alpha=0.5, label="Class 1")
    axes[1].set_title("LDA Projection (1D)")
    axes[1].set_xlabel("LD1")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig("02_Classification/01_LDA/lda_scratch.png", dpi=150)
    plt.show()
