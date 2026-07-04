"""
Stepwise Regression — From Scratch

Forward Stepwise Selection을 NumPy/SciPy로 구현합니다.
각 단계에서 가장 큰 F-statistic 감소를 보이는 변수를 추가합니다.

References:
    - Efroymson (1960)
"""

import numpy as np
from scipy import stats


class ForwardStepwiseRegression:
    """Forward Stepwise 변수 선택 + OLS 회귀."""

    def __init__(self, significance_level: float = 0.05):
        self.significance_level = significance_level
        self.selected_features = []
        self.coefficients = None

    def _ols_fit(self, X: np.ndarray, y: np.ndarray):
        """OLS로 계수와 잔차를 계산."""
        X_b = np.c_[np.ones(X.shape[0]), X]
        beta = np.linalg.lstsq(X_b, y, rcond=None)[0]
        y_pred = X_b @ beta
        residuals = y - y_pred
        return beta, residuals

    def _partial_f_test(self, y: np.ndarray, resid_reduced: np.ndarray,
                        resid_full: np.ndarray, df_reduced: int, df_full: int) -> tuple:
        """부분 F-검정: 변수 추가의 유의성을 검정."""
        ss_reduced = np.sum(resid_reduced ** 2)
        ss_full = np.sum(resid_full ** 2)
        n = len(y)

        numerator = (ss_reduced - ss_full) / (df_full - df_reduced)
        denominator = ss_full / (n - df_full - 1)

        if denominator == 0:
            return np.inf, 0.0

        f_stat = numerator / denominator
        p_value = 1 - stats.f.cdf(f_stat, df_full - df_reduced, n - df_full - 1)
        return f_stat, p_value

    def fit(self, X: np.ndarray, y: np.ndarray) -> "ForwardStepwiseRegression":
        n_samples, n_features = X.shape
        remaining = list(range(n_features))
        self.selected_features = []

        # 초기: intercept만 있는 모델
        current_resid = y - np.mean(y)

        while remaining:
            best_f = -np.inf
            best_p = 1.0
            best_feature = None
            best_resid = None

            for feat in remaining:
                candidate = self.selected_features + [feat]
                X_candidate = X[:, candidate]
                _, resid = self._ols_fit(X_candidate, y)

                f_stat, p_val = self._partial_f_test(
                    y, current_resid, resid,
                    df_reduced=len(self.selected_features) + 1,
                    df_full=len(candidate) + 1,
                )

                if f_stat > best_f:
                    best_f = f_stat
                    best_p = p_val
                    best_feature = feat
                    best_resid = resid

            if best_p < self.significance_level:
                self.selected_features.append(best_feature)
                remaining.remove(best_feature)
                current_resid = best_resid
                print(f"  + Added feature {best_feature} (p={best_p:.6f})")
            else:
                break

        # 최종 모델 학습
        if self.selected_features:
            X_final = X[:, self.selected_features]
            self.coefficients, _ = self._ols_fit(X_final, y)
        else:
            self.coefficients = np.array([np.mean(y)])

        return self

    def predict(self, X: np.ndarray) -> np.ndarray:
        if not self.selected_features:
            return np.full(X.shape[0], self.coefficients[0])
        X_sel = X[:, self.selected_features]
        X_b = np.c_[np.ones(X_sel.shape[0]), X_sel]
        return X_b @ self.coefficients


# --- Demo ---
if __name__ == "__main__":
    np.random.seed(42)

    # 10개 특성 중 3개만 실제로 유의미
    n_samples = 200
    X = np.random.randn(n_samples, 10)
    y = 3 * X[:, 0] - 2 * X[:, 3] + 1.5 * X[:, 7] + np.random.randn(n_samples) * 0.5

    print("Forward Stepwise Selection:")
    model = ForwardStepwiseRegression(significance_level=0.05)
    model.fit(X, y)

    print(f"\nSelected features: {model.selected_features}")
    print(f"Expected features: [0, 3, 7]")
    print(f"Coefficients: {model.coefficients}")

    y_pred = model.predict(X)
    ss_res = np.sum((y - y_pred) ** 2)
    ss_tot = np.sum((y - np.mean(y)) ** 2)
    print(f"R²: {1 - ss_res / ss_tot:.4f}")
