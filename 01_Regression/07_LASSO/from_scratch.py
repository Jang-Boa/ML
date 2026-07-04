"""
LASSO (Least Absolute Shrinkage and Selection Operator) — From Scratch

Coordinate Descent 알고리즘으로 LASSO를 구현합니다.
목적함수: (1/2n) ||y - Xβ||² + α Σ|βⱼ|

References:
    - Tibshirani (1996)
"""

import numpy as np
import matplotlib.pyplot as plt


class LassoRegression:
    """Coordinate Descent 기반 LASSO 회귀."""

    def __init__(self, alpha: float = 1.0, n_iters: int = 1000, tol: float = 1e-6):
        self.alpha = alpha
        self.n_iters = n_iters
        self.tol = tol
        self.weights = None
        self.bias = None

    @staticmethod
    def _soft_threshold(rho: float, alpha: float) -> float:
        """Soft thresholding operator."""
        if rho > alpha:
            return rho - alpha
        elif rho < -alpha:
            return rho + alpha
        else:
            return 0.0

    def fit(self, X: np.ndarray, y: np.ndarray) -> "LassoRegression":
        n_samples, n_features = X.shape
        self.weights = np.zeros(n_features)
        self.bias = np.mean(y)

        for iteration in range(self.n_iters):
            weights_old = self.weights.copy()

            for j in range(n_features):
                # j번째 변수를 제외한 잔차
                residual = y - self.bias - X @ self.weights + X[:, j] * self.weights[j]
                rho = X[:, j] @ residual / n_samples

                # Soft thresholding
                self.weights[j] = self._soft_threshold(rho, self.alpha) / (
                    np.sum(X[:, j] ** 2) / n_samples
                )

            self.bias = np.mean(y - X @ self.weights)

            # 수렴 체크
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

    # 희소(sparse) 데이터: 10개 특성 중 3개만 유의미
    n_samples = 100
    X = np.random.randn(n_samples, 10)
    true_weights = np.array([3, 0, 0, -2, 0, 0, 0, 1.5, 0, 0])
    y = X @ true_weights + np.random.randn(n_samples) * 0.5

    model = LassoRegression(alpha=0.1)
    model.fit(X, y)

    print(f"True weights:      {true_weights}")
    print(f"Estimated weights: {np.round(model.weights, 3)}")
    print(f"R²: {model.r_squared(X, y):.4f}")
    print(f"Non-zero coefficients: {np.sum(model.weights != 0)}")

    # Coefficient path
    alphas = np.logspace(-3, 1, 50)
    coefs = []
    for alpha in alphas:
        m = LassoRegression(alpha=alpha)
        m.fit(X, y)
        coefs.append(m.weights.copy())

    coefs = np.array(coefs)

    plt.figure(figsize=(10, 6))
    for i in range(10):
        plt.plot(alphas, coefs[:, i], label=f"Feature {i}")
    plt.xscale("log")
    plt.xlabel("Alpha (λ)")
    plt.ylabel("Coefficient value")
    plt.title("LASSO — Coefficient paths (from scratch)")
    plt.legend(fontsize=8)
    plt.grid(True, alpha=0.3)
    plt.tight_layout()
    plt.savefig("07_LASSO/lasso_scratch.png", dpi=150)
    plt.show()
