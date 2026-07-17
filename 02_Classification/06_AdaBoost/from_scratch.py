"""
AdaBoost — From Scratch

Adaptive Boosting을 NumPy만 사용하여 구현합니다.
약한 분류기(Decision Stump)를 순차적으로 결합하여 강한 분류기를 만듭니다.

References:
    - Freund, Y. & Schapire, R. E. (1997)
"""

import numpy as np
import matplotlib.pyplot as plt


class DecisionStump:
    """결정 그루터기 (깊이 1 결정 트리) — 약한 분류기."""

    def __init__(self):
        self.feature = None
        self.threshold = None
        self.polarity = 1  # 1 or -1

    def predict(self, X: np.ndarray) -> np.ndarray:
        n_samples = X.shape[0]
        predictions = np.ones(n_samples)
        if self.polarity == 1:
            predictions[X[:, self.feature] < self.threshold] = -1
        else:
            predictions[X[:, self.feature] >= self.threshold] = -1
        return predictions


class AdaBoost:
    """AdaBoost 분류기 (Decision Stump 사용)."""

    def __init__(self, n_estimators: int = 50):
        self.n_estimators = n_estimators
        self.stumps = []
        self.alphas = []

    def fit(self, X: np.ndarray, y: np.ndarray) -> "AdaBoost":
        n_samples, n_features = X.shape
        # 레이블을 {-1, +1}로 변환
        y_ = np.where(y <= 0, -1, 1)

        # 초기 샘플 가중치
        w = np.full(n_samples, 1 / n_samples)

        for _ in range(self.n_estimators):
            stump = DecisionStump()
            min_error = float('inf')

            # 최적 stump 찾기
            for feature in range(n_features):
                thresholds = np.unique(X[:, feature])
                for threshold in thresholds:
                    for polarity in [1, -1]:
                        predictions = np.ones(n_samples)
                        if polarity == 1:
                            predictions[X[:, feature] < threshold] = -1
                        else:
                            predictions[X[:, feature] >= threshold] = -1

                        error = np.sum(w[predictions != y_])

                        if error < min_error:
                            min_error = error
                            stump.feature = feature
                            stump.threshold = threshold
                            stump.polarity = polarity

            # 분류기 가중치 alpha
            eps = 1e-10
            alpha = 0.5 * np.log((1 - min_error + eps) / (min_error + eps))

            # 샘플 가중치 업데이트
            predictions = stump.predict(X)
            w *= np.exp(-alpha * y_ * predictions)
            w /= np.sum(w)  # 정규화

            self.stumps.append(stump)
            self.alphas.append(alpha)

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        # 가중 다수결: sign(sum(alpha_t * h_t(x)))
        stump_preds = np.array([alpha * stump.predict(X)
                                for stump, alpha
                                in zip(self.stumps, self.alphas)])
        y_pred = np.sign(np.sum(stump_preds, axis=0))
        return np.where(y_pred == -1, 0, 1)

    def accuracy(self, X: np.ndarray, y: np.ndarray) -> float:
        return np.mean(self.predict(X) == y)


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

    model = AdaBoost(n_estimators=50)
    model.fit(X, y)

    acc = model.accuracy(X, y)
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
    plt.title(f"AdaBoost (n_estimators={model.n_estimators}, from scratch)")
    plt.xlabel("x1")
    plt.ylabel("x2")
    plt.legend()
    plt.tight_layout()
    plt.savefig("02_Classification/06_AdaBoost/adaboost_scratch.png", dpi=150)
    plt.show()
