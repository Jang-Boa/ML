# 2026 Machine Learning from Scratch & with Libraries

머신러닝 알고리즘들을 **from scratch** (NumPy 기반)와 **sklearn/pytorch** 기반으로 각각 구현합니다.
각 알고리즘의 원 논문 레퍼런스를 포함하며, 역사적 순서대로 정리합니다.

## Setup

```bash
pip install numpy scipy scikit-learn matplotlib jupyter
```

## 목차

### [01. Regression](01_Regression/)
| # | 알고리즘 | 연도 | from scratch | sklearn/pytorch |
|---|---------|------|:---:|:---:|
| 01 | OLS (Ordinary Least Squares) | 1805 | [code](01_Regression/01_OLS/from_scratch.py) | [code](01_Regression/01_OLS/with_sklearn.py) |
| 02 | Polynomial Regression | 1815 | [code](01_Regression/02_Polynomial_Regression/from_scratch.py) | [code](01_Regression/02_Polynomial_Regression/with_sklearn.py) |
| 03 | Logistic Regression | 1944 | [code](01_Regression/03_Logistic_Regression/from_scratch.py) | [code](01_Regression/03_Logistic_Regression/with_sklearn.py) |
| 04 | Stepwise Regression | 1960 | [code](01_Regression/04_Stepwise_Regression/from_scratch.py) | [code](01_Regression/04_Stepwise_Regression/with_sklearn.py) |
| 05 | Ridge Regression (L2) | 1970 | [code](01_Regression/05_Ridge_Regression/from_scratch.py) | [code](01_Regression/05_Ridge_Regression/with_sklearn.py) |
| 06 | Bayesian Linear Regression | 1972 | [code](01_Regression/06_Bayesian_Linear_Regression/from_scratch.py) | [code](01_Regression/06_Bayesian_Linear_Regression/with_sklearn.py) |
| 07 | LASSO (L1) | 1996 | [code](01_Regression/07_LASSO/from_scratch.py) | [code](01_Regression/07_LASSO/with_sklearn.py) |
| 08 | Elastic Net (L1+L2) | 2005 | [code](01_Regression/08_Elastic_Net/from_scratch.py) | [code](01_Regression/08_Elastic_Net/with_sklearn.py) |

### [02. Classification](02_Classification/)
| # | 알고리즘 | 연도 | from scratch | sklearn/pytorch |
|---|---------|------|:---:|:---:|
| 01 | LDA (Linear Discriminant Analysis) | 1936 | [code](02_Classification/01_LDA/from_scratch.py) | [code](02_Classification/01_LDA/with_sklearn.py) |
| 02 | KNN (K-Nearest Neighbors) | 1951 | [code](02_Classification/02_KNN/from_scratch.py) | [code](02_Classification/02_KNN/with_sklearn.py) |
| 03 | Naive Bayes | 1960s | [code](02_Classification/03_Naive_Bayes/from_scratch.py) | [code](02_Classification/03_Naive_Bayes/with_sklearn.py) |
| 04 | Decision Tree (CART) | 1984 | [code](02_Classification/04_Decision_Tree/from_scratch.py) | [code](02_Classification/04_Decision_Tree/with_sklearn.py) |
| 05 | SVM (Support Vector Machine) | 1995 | [code](02_Classification/05_SVM/from_scratch.py) | [code](02_Classification/05_SVM/with_sklearn.py) |
| 06 | AdaBoost | 1997 | [code](02_Classification/06_AdaBoost/from_scratch.py) | [code](02_Classification/06_AdaBoost/with_sklearn.py) |
| 07 | Random Forest | 2001 | [code](02_Classification/07_Random_Forest/from_scratch.py) | [code](02_Classification/07_Random_Forest/with_sklearn.py) |
| 08 | Gradient Boosting / XGBoost | 2001/2016 | [code](02_Classification/08_Gradient_Boosting/from_scratch.py) | [code](02_Classification/08_Gradient_Boosting/with_sklearn.py) |

### [03. Clustering](03_Clustering/)
| # | 알고리즘 | 연도 | from scratch | sklearn |
|---|---------|------|:---:|:---:|
| 01 | K-Means | 1957 | [code](03_Clustering/01_K-Means/from_scratch.py) | [code](03_Clustering/01_K-Means/with_sklearn.py) |
| 02 | Hierarchical Clustering | 1963 | [code](03_Clustering/02_Hierarchical_Clustering/from_scratch.py) | [code](03_Clustering/02_Hierarchical_Clustering/with_sklearn.py) |
| 03 | GMM (Gaussian Mixture Model) | 1977 | [code](03_Clustering/03_GMM/from_scratch.py) | [code](03_Clustering/03_GMM/with_sklearn.py) |
| 04 | DBSCAN | 1996 | [code](03_Clustering/04_DBSCAN/from_scratch.py) | [code](03_Clustering/04_DBSCAN/with_sklearn.py) |
| 05 | Mean Shift | 1975 | [code](03_Clustering/05_Mean_Shift/from_scratch.py) | [code](03_Clustering/05_Mean_Shift/with_sklearn.py) |
| 06 | Spectral Clustering | 2001 | [code](03_Clustering/06_Spectral_Clustering/from_scratch.py) | [code](03_Clustering/06_Spectral_Clustering/with_sklearn.py) |
| 07 | HDBSCAN | 2013 | [code](03_Clustering/07_HDBSCAN/from_scratch.py) | [code](03_Clustering/07_HDBSCAN/with_sklearn.py) |
| 08 | K-Medoids (PAM) | 1987 | [code](03_Clustering/08_K-Medoids/from_scratch.py) | [code](03_Clustering/08_K-Medoids/with_sklearn.py) |

*더 많은 알고리즘 카테고리 (Dimensionality Reduction, Neural Networks 등)는 추가 예정*
