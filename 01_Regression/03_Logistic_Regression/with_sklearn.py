"""
Logistic Regression — With scikit-learn

sklearn.linear_model.LogisticRegression을 사용한 로지스틱 회귀.

References:
    - Berkson (1944), Cox (1958)
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.datasets import make_classification
from sklearn.linear_model import LogisticRegression
from sklearn.model_selection import train_test_split
from sklearn.metrics import accuracy_score, classification_report


# --- Demo ---
if __name__ == "__main__":
    np.random.seed(42)

    X, y = make_classification(
        n_samples=200, n_features=2, n_redundant=0,
        n_clusters_per_class=1, random_state=42,
    )
    X_train, X_test, y_train, y_test = train_test_split(X, y, test_size=0.2, random_state=42)

    model = LogisticRegression(random_state=42)
    model.fit(X_train, y_train)

    y_pred = model.predict(X_test)
    print(f"Train Accuracy: {accuracy_score(y_train, model.predict(X_train)):.4f}")
    print(f"Test Accuracy:  {accuracy_score(y_test, y_pred):.4f}")
    print(f"\n{classification_report(y_test, y_pred)}")

    # 시각화: Decision Boundary
    x_min, x_max = X[:, 0].min() - 1, X[:, 0].max() + 1
    y_min, y_max = X[:, 1].min() - 1, X[:, 1].max() + 1
    xx, yy = np.meshgrid(np.linspace(x_min, x_max, 200), np.linspace(y_min, y_max, 200))
    Z = model.predict(np.c_[xx.ravel(), yy.ravel()]).reshape(xx.shape)

    plt.contourf(xx, yy, Z, alpha=0.3, cmap="RdBu")
    plt.scatter(X_test[:, 0], X_test[:, 1], c=y_test, cmap="RdBu", edgecolors="k")
    plt.title("Decision Boundary (scikit-learn)")
    plt.xlabel("Feature 1")
    plt.ylabel("Feature 2")
    plt.tight_layout()
    plt.savefig("03_Logistic_Regression/logistic_sklearn.png", dpi=150)
    plt.show()
