"""
Elastic Net (L1 + L2 Regularization) — From Scratch

Coordinate Descent로 Elastic Net을 구현합니다.
목적함수: (1/2n) ||y - Xβ||² + α * l1_ratio * Σ|βⱼ| + α * (1-l1_ratio)/2 * Σβⱼ²

References:
    - Zou & Hastie (2005)
"""

import numpy as np
import matplotlib.pyplot as plt


class ElasticNetRegression:
    """Coordinate Descent 기반 Elastic Net 회귀."""

    def __init__(self, alpha: float = 1.0, l1_ratio: float = 0.5,
                 n_iters: int = 1000, tol: float = 1e-6):
        self.alpha = alpha
        self.l1_ratio = l1_ratio  # 0이면 Ridge, 1이면 LASSO
        self.n_iters = n_iters
        self.tol = tol
        self.weights = None
        self.bias = None

    @staticmethod
    def _soft_threshold(rho: float, alpha: float) -> float:
        if rho > alpha:
            return rho - alpha
        elif rho < -alpha:
            return rho + alpha
        else:
            return 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ElasticNetRegression":
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = np.mean(y)

        l1_penalty = self.alpha * self.l1_ratio
        l2_penalty = self.alpha * (1 - self.l1_ratio)

        for iteration in range(self.n_iters):
            weights_old = self.weights.copy()

            for j in range(n_features):
                residual = y - self.bias - X @ self.weights + X[:, j] * self.weights[j]
                rho = X[:, j] @ residual / n_samples

                # Soft thresholding + L2 shrinkage
                self.weights[j] = self._soft_threshold(rho, l1_penalty) / (
                    np.sum(X[:, j] ** 2) / n_samples + l2_penalty
                )

            self.bias = np.mean(y - X @ self.weights)

            if np.max(np.abs(self.weights - weights_old)) < self.tol:
                break

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        return X @ self.weights + self.bias

    def r_squared(self, X: np.ndarray, y: np.ndarray) -> float:
        y_pred = self.predict(X)
        ss_res = np.sum((y - y_pred) ** 2)
        ss_tot = np.sum((y - np.mean(y)) ** 2)
        return 1 - ss_res / ss_tot


# --- Demo ---
if __name__ == "__main__":
    np.random.seed(42)

    # 상관된 특성 + 희소 구조
    n_samples = 100
    X1 = np.random.randn(n_samples)
    X2 = X1 + np.random.randn(n_samples) * 0.1  # X1과 상관
    X3 = np.random.randn(n_samples)
    X_rest = np.random.randn(n_samples, 7)  # 무관한 특성
    X = np.column_stack([X1, X2, X3, X_rest])

    y = 2 * X1 + 2 * X2 + 3 * X3 + np.random.randn(n_samples) * 0.5

    print("=== Elastic Net (l1_ratio=0.5) ===")
    model_en = ElasticNetRegression(alpha=0.1, l1_ratio=0.5)
    model_en.fit(X, y)
    print(f"Weights: {np.round(model_en.weights, 3)}")
    print(f"R²: {model_en.r_squared(X, y):.4f}")

    print("\n=== LASSO-like (l1_ratio=0.9) ===")
    model_l1 = ElasticNetRegression(alpha=0.1, l1_ratio=0.9)
    model_l1.fit(X, y)
    print(f"Weights: {np.round(model_l1.weights, 3)}")

    print("\n=== Ridge-like (l1_ratio=0.1) ===")
    model_l2 = ElasticNetRegression(alpha=0.1, l1_ratio=0.1)
    model_l2.fit(X, y)
    print(f"Weights: {np.round(model_l2.weights, 3)}")

    # l1_ratio에 따른 계수 변화 시각화
    ratios = np.linspace(0.01, 0.99, 50)
    coefs = []
    for r in ratios:
        m = ElasticNetRegression(alpha=0.1, l1_ratio=r)
        m.fit(X, y)
        coefs.append(m.weights.copy())

    coefs = np.array(coefs)

    plt.figure(figsize=(10, 6))
    for i in range(3):
        plt.plot(ratios, coefs[:, i], label=f"Feature {i}", linewidth=2)
    for i in range(3, 10):
        plt.plot(ratios, coefs[:, i], alpha=0.4, linestyle="--")
    plt.xlabel("L1 Ratio")
    plt.ylabel("Coefficient value")
    plt.title("Elastic Net — Coefficients vs L1 Ratio (from scratch)")
    plt.legend()
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("08_Elastic_Net/elasticnet_scratch.png", dpi=150)
    plt.show()
