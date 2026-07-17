"""
Gradient Boosting / XGBoost — With scikit-learn

sklearn.ensemble.GradientBoostingClassifier를 사용한 구현.
XGBoost가 설치되어 있으면 비교도 수행.

References:
    - Friedman, J. H. (2001). "Greedy Function Approximation."
    - Chen, T. & Guestrin, C. (2016). "XGBoost."
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.ensemble import GradientBoostingClassifier
from sklearn.metrics import accuracy_score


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

    # --- sklearn GradientBoosting ---
    model = GradientBoostingClassifier(
        n_estimators=100, learning_rate=0.1, max_depth=3, random_state=42
    )
    model.fit(X, y)
    y_pred = model.predict(X)
    acc = accuracy_score(y, y_pred)
    print(f"[sklearn GradientBoosting] Accuracy: {acc:.4f}")

    # --- XGBoost (optional) ---
    try:
        from xgboost import XGBClassifier
        xgb_model = XGBClassifier(
            n_estimators=100, learning_rate=0.1, max_depth=3,
            use_label_encoder=False, eval_metric='logloss',
            random_state=42
        )
        xgb_model.fit(X, y)
        xgb_pred = xgb_model.predict(X)
        xgb_acc = accuracy_score(y, xgb_pred)
        print(f"[XGBoost]                 Accuracy: {xgb_acc:.4f}")
        has_xgb = True
    except ImportError:
        print("[XGBoost] not installed. pip install xgboost to compare.")
        has_xgb = False

    # 결정 경계 시각화
    n_plots = 2 if has_xgb else 1
    fig, axes = plt.subplots(1, n_plots, figsize=(7 * n_plots, 6))
    if n_plots == 1:
        axes = [axes]

    h = 0.1
    x_min, x_max = X[:, 0].min() - 0.5, X[:, 0].max() + 0.5
    y_min, y_max = X[:, 1].min() - 0.5, X[:, 1].max() + 0.5
    xx, yy = np.meshgrid(np.arange(x_min, x_max, h),
                         np.arange(y_min, y_max, h))

    models = [("sklearn GradientBoosting", model)]
    if has_xgb:
        models.append(("XGBoost", xgb_model))

    for ax, (name, m) in zip(axes, models):
        Z = m.predict(np.c_[xx.ravel(), yy.ravel()])
        Z = Z.reshape(xx.shape)
        ax.contourf(xx, yy, Z, alpha=0.3, cmap=plt.cm.RdYlBu)
        ax.scatter(X0[:, 0], X0[:, 1], alpha=0.6, label="Class 0")
        ax.scatter(X1[:, 0], X1[:, 1], alpha=0.6, label="Class 1")
        ax.set_title(f"{name}")
        ax.set_xlabel("x1")
        ax.set_ylabel("x2")
        ax.legend()

    plt.tight_layout()
    plt.savefig("02_Classification/08_Gradient_Boosting/gb_sklearn.png",
                dpi=150)
    plt.show()
