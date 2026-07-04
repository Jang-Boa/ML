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

*더 많은 알고리즘 카테고리 (Classification, Clustering, Neural Networks 등)는 추가 예정*
