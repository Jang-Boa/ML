"""
Support Vector Machine (SVM) — With scikit-learn

sklearn.svm.SVC를 사용한 SVM 구현. 선형 및 RBF 커널 비교.

References:
    - Vapnik, V. & Cortes, C. (1995)
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.svm import SVC
from sklearn.metrics import accuracy_score


# --- Demo ---
if __name__ == "__main__":
    np.random.seed(42)

    # 2클래스 데이터
    n = 100
    X0 = np.random.randn(n, 2) + np.array([2, 2])
    X1 = np.random.randn(n, 2) + np.array([-2, -2])
    X = np.vstack([X0, X1])
    y = np.array([0] * n + [1] * n)

    fig, axes = plt.subplots(1, 2, figsize=(14, 6))

    for i, kernel in enumerate(["linear", "rbf"]):
        model = SVC(kernel=kernel, C=1.0)
        model.fit(X, y)

        y_pred = model.predict(X)
        acc = accuracy_score(y, y_pred)
        print(f"[{kernel}] Accuracy: {acc:.4f}, "
              f"Support vectors: {model.n_support_}")

        # 결정 경계
        h = 0.2
        x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
        y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
        xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                             np.arange(y_min, y_max, h))
        Z = model.predict(np.c_[xx.ravel(), yy.ravel()])
        Z = Z.reshape(xx.shape)

        axes[i].contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.RdYlBu)
        axes[i].scatter(X0[:, 0], X0[:, 1], alpha=0.6, label="Class 0")
        axes[i].scatter(X1[:, 0], X1[:, 1], alpha=0.6, label="Class 1")
        # 서포트 벡터 표시
        axes[i].scatter(model.support_vectors_[:, 0],
                        model.support_vectors_[:, 1],
                        s=100, facecolors='none', edgecolors='k',
                        linewidths=1.5, label="Support vectors")
        axes[i].set_title(f"SVM ({kernel} kernel, scikit-learn)")
        axes[i].set_xlabel("x1")
        axes[i].set_ylabel("x2")
        axes[i].legend()

    plt.tight_layout()
    plt.savefig("02_Classification/05_SVM/svm_sklearn.png", dpi=150)
    plt.show()
