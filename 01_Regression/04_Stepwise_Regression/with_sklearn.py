"""
Stepwise Regression — With scikit-learn

sklearn에는 직접적인 stepwise regression이 없으므로,
SequentialFeatureSelector (forward selection)를 사용합니다.

References:
    - Efroymson (1960)
"""

import numpy as np
from sklearn.linear_model import LinearRegression
from sklearn.feature_selection import SequentialFeatureSelector
from sklearn.metrics import r2_score


# --- Demo ---
if __name__ == "__main__":
    np.random.seed(42)

    # 10개 특성 중 3개만 실제로 유의미
    n_samples = 200
    X = np.random.randn(n_samples, 10)
    y = 3 * X[:, 0] - 2 * X[:, 3] + 1.5 * X[:, 7] + np.random.randn(n_samples) * 0.5

    estimator = LinearRegression()

    # Forward Selection
    sfs = SequentialFeatureSelector(
        estimator, n_features_to_select=3, direction="forward", scoring="r2",
    )
    sfs.fit(X, y)

    selected_mask = sfs.get_support()
    selected_features = list(np.where(selected_mask)[0])
    print(f"Selected features (forward): {selected_features}")
    print(f"Expected features: [0, 3, 7]")

    # 선택된 특성으로 최종 모델 학습
    X_selected = sfs.transform(X)
    model = LinearRegression()
    model.fit(X_selected, y)
    y_pred = model.predict(X_selected)

    print(f"R²: {r2_score(y, y_pred):.4f}")
    print(f"Coefficients: {model.coef_}")
    print(f"Intercept: {model.intercept_:.4f}")
