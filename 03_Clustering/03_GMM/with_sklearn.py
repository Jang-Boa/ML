"""
Gaussian Mixture Model (GMM) — With scikit-learn

sklearn.mixture.GaussianMixture를 사용한 GMM 구현.

References:
    - Dempster, A. P. et al. (1977). "Maximum Likelihood from Incomplete Data via the EM Algorithm."
"""

import numpy as np
import matplotlib.pyplot as plt
from sklearn.mixture import GaussianMixture
from matplotlib.patches import Ellipse


def draw_ellipse(mean, cov, ax, n_std=2.0, **kwargs):
    """공분산 행렬을 타원으로 시각화."""
    vals, vecs = np.linalg.eigh(cov)
    angle = np.degrees(np.arctan2(vecs[1, 0], vecs[0, 0]))
    width, height = 2 * n_std * np.sqrt(vals)
    ellipse = Ellipse(xy=mean, width=width, height=height, angle=angle,
                      **kwargs)
    ax.add_patch(ellipse)


# --- Demo ---
if __name__ == "__main__":
    np.random.seed(42)

    # 3개 가우시안 클러스터
    X0 = np.random.randn(100, 2) @ np.array([[1, 0.5], [0.5, 1]]) + [0, 5]
    X1 = np.random.randn(100, 2) @ np.array([[1, -0.3], [-0.3, 0.5]]) + [5, 0]
    X2 = np.random.randn(100, 2) * 0.5 + np.array([-4, -1])
    X = np.vstack([X0, X1, X2])

    model = GaussianMixture(n_components=3, random_state=42)
    model.fit(X)
    labels = model.predict(X)

    print(f"K = {model.n_components}")
    print(f"Weights: {model.weights_.round(3)}")
    print(f"BIC: {model.bic(X):.2f}")
    print(f"AIC: {model.aic(X):.2f}")

    # 시각화
    fig, ax = plt.subplots(figsize=(8, 6))
    colors = plt.cm.tab10.colors
    for c in range(model.n_components):
        cluster = X[labels == c]
        ax.scatter(cluster[:, 0], cluster[:, 1], alpha=0.6, color=colors[c],
                   label=f"Cluster {c}")
        draw_ellipse(model.means_[c], model.covariances_[c], ax,
                     alpha=0.2, color=colors[c])

    ax.scatter(model.means_[:, 0], model.means_[:, 1],
               c='black', marker='X', s=200, label="Means")
    ax.set_title("GMM Clustering (scikit-learn)")
    ax.set_xlabel("x1")
    ax.set_ylabel("x2")
    ax.legend()
    plt.tight_layout()
    plt.savefig("03_Clustering/03_GMM/gmm_sklearn.png", dpi=150)
    plt.show()
