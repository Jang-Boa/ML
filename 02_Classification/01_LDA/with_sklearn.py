"""
Linear Discriminant Analysis (LDA) — With scikit-learn

sklearn.discriminant_analysis.LinearDiscriminantAnalysis를 사용한 LDA 구현.

References:
    - Fisher, R. A. (1936)
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.discriminant_analysis import LinearDiscriminantAnalysis
from sklearn.metrics import accuracy_score


# --- Demo ---
if __name__ == "__main__":
    np.random.seed(42)

    # 2클래스 2D 데이터 생성
    n = 100
    X0 = np.random.randn(n, 2) + np.array([2, 2])
    X1 = np.random.randn(n, 2) + np.array([-2, -2])
    X = np.vstack([X0, X1])
    y = np.array([0] * n + [1] * n)

    model = LinearDiscriminantAnalysis()
    model.fit(X, y)

    y_pred = model.predict(X)
    acc = accuracy_score(y, y_pred)
    print(f"Accuracy: {acc:.4f}")

    # 1D 투영
    X_proj = model.transform(X)

    # 시각화
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))

    axes[0].scatter(X0[:, 0], X0[:, 1], alpha=0.5, label="Class 0")
    axes[0].scatter(X1[:, 0], X1[:, 1], alpha=0.5, label="Class 1")
    axes[0].set_title("LDA Classification (scikit-learn)")
    axes[0].set_xlabel("x1")
    axes[0].set_ylabel("x2")
    axes[0].legend()

    axes[1].hist(X_proj[:n], bins=20, alpha=0.5, label="Class 0")
    axes[1].hist(X_proj[n:], bins=20, alpha=0.5, label="Class 1")
    axes[1].set_title("LDA Projection (1D)")
    axes[1].set_xlabel("LD1")
    axes[1].legend()

    plt.tight_layout()
    plt.savefig("02_Classification/01_LDA/lda_sklearn.png", dpi=150)
    plt.show()
