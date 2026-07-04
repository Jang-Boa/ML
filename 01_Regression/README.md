# Regression Algorithms

회귀(Regression) 알고리즘들을 역사적 순서대로 정리합니다.
각 알고리즘마다 **from scratch** 구현과 **sklearn/pytorch** 기반 구현을 포함합니다.

---

## 목차 (시간순)

| # | 알고리즘 | 연도 | 핵심 저자 |
|---|---------|------|----------|
| 01 | [OLS (Ordinary Least Squares)](#01-ols) | 1805 | Legendre, Gauss |
| 02 | [Polynomial Regression](#02-polynomial-regression) | 1815 | Gergonne |
| 03 | [Logistic Regression](#03-logistic-regression) | 1944/1958 | Berkson, Cox |
| 04 | [Stepwise Regression](#04-stepwise-regression) | 1960 | Efroymson |
| 05 | [Ridge Regression (L2)](#05-ridge-regression) | 1970 | Hoerl & Kennard |
| 06 | [Bayesian Linear Regression](#06-bayesian-linear-regression) | 1972 | Lindley & Smith |
| 07 | [LASSO (L1)](#07-lasso) | 1996 | Tibshirani |
| 08 | [Elastic Net (L1+L2)](#08-elastic-net) | 2005 | Zou & Hastie |

---

## 01. OLS

**Ordinary Least Squares (최소제곱법)**

잔차의 제곱합을 최소화하여 선형 모델의 파라미터를 추정하는 가장 기본적인 회귀 방법.

### 모델

$$\hat{y} = X\beta = \beta_0 + \beta_1 x_1 + \beta_2 x_2 + \cdots + \beta_p x_p$$

### 목적함수

잔차 제곱합(RSS)을 최소화:

$$\min_\beta \; \text{RSS} = \min_\beta \sum_{i=1}^{n} (y_i - \hat{y}_i)^2 = \min_\beta \|y - X\beta\|^2$$

### 풀이 (정규방정식)

목적함수를 $\beta$에 대해 미분하고 0으로 놓으면:

$$\frac{\partial}{\partial \beta} \|y - X\beta\|^2 = -2X^T(y - X\beta) = 0$$

$$X^TX\beta = X^Ty$$

$$\boxed{\hat{\beta} = (X^TX)^{-1}X^Ty}$$

> **직관**: 데이터 점들과 예측선 사이의 수직 거리(잔차)의 제곱합이 최소가 되는 직선을 찾는 것. $X^TX$가 역행렬을 가져야 하며, 다중공선성이 있으면 불안정해진다.

**핵심 논문:**
- Legendre, A.-M. (1805). *Nouvelles méthodes pour la détermination des orbites des comètes*. Courcier, Paris.
  - [영문 번역 (부록)](https://www.york.ac.uk/depts/maths/histstat/legendre.pdf)
- Gauss, C. F. (1809). *Theoria Motus Corporum Coelestium*. F. Perthes and I. H. Besser, Hamburg.
  - 최소제곱법에 대한 확률론적 정당화 (정규분포와의 연결)

**구현:**
- [`from_scratch.py`](01_OLS/from_scratch.py) — NumPy만 사용한 OLS 구현
- [`with_sklearn.py`](01_OLS/with_sklearn.py) — scikit-learn LinearRegression 사용

---

## 02. Polynomial Regression

**다항 회귀**

독립 변수의 다항식(n차)으로 종속 변수를 모델링. OLS의 확장.

### 모델

입력 $x$를 $d$차 다항식으로 확장한 뒤 선형 회귀를 적용:

$$\hat{y} = \beta_0 + \beta_1 x + \beta_2 x^2 + \cdots + \beta_d x^d$$

### 특성 변환

원래 입력 $x$를 다음과 같이 변환:

$$\phi(x) = [1, \; x, \; x^2, \; \ldots, \; x^d]$$

변환된 특성 행렬 $\Phi$에 대해 OLS를 적용:

$$\boxed{\hat{\beta} = (\Phi^T\Phi)^{-1}\Phi^Ty}$$

> **직관**: 본질적으로는 여전히 "선형" 회귀다. 파라미터 $\beta$에 대해 선형이기 때문. 단, 입력 공간을 비선형으로 확장한 것. $d$가 커지면 과적합(overfitting) 위험이 증가한다.

**핵심 논문:**
- Gergonne, J. D. (1815). "Application de la méthode des moindres quarrés à l'interpolation des suites."
  - Stigler, S. M. (1974). 영문 번역 및 해설. *Historia Mathematica*, 1(4), 431-447.
  - DOI: [10.1016/0315-0860(74)90033-0](https://doi.org/10.1016/0315-0860(74)90033-0)

**구현:**
- [`from_scratch.py`](02_Polynomial_Regression/from_scratch.py) — NumPy만 사용한 다항 회귀 구현
- [`with_sklearn.py`](02_Polynomial_Regression/with_sklearn.py) — scikit-learn PolynomialFeatures + LinearRegression 사용

---

## 03. Logistic Regression

**로지스틱 회귀**

이진 분류를 위한 회귀 모델. 시그모이드 함수를 사용하여 확률을 출력.

### 모델

시그모이드(logistic) 함수를 통해 선형 결합을 확률로 변환:

$$P(y=1|x) = \sigma(z) = \frac{1}{1 + e^{-z}}, \quad z = \beta_0 + \beta_1 x_1 + \cdots + \beta_p x_p$$

이를 역으로 풀면 **logit** (로그 오즈):

$$\log \frac{P(y=1|x)}{1 - P(y=1|x)} = X\beta$$

### 손실함수 (Binary Cross-Entropy)

$$\boxed{J(\beta) = -\frac{1}{n}\sum_{i=1}^{n}\left[y_i \log(\hat{y}_i) + (1-y_i)\log(1-\hat{y}_i)\right]}$$

### 경사하강법 업데이트

OLS와 달리 닫힌 해(closed-form solution)가 없으므로 경사하강법을 사용:

$$\frac{\partial J}{\partial \beta} = \frac{1}{n}X^T(\hat{y} - y)$$

$$\beta \leftarrow \beta - \alpha \cdot \frac{1}{n}X^T(\hat{y} - y)$$

> **직관**: 선형 회귀의 출력을 시그모이드 함수에 통과시켜 0~1 사이의 확률값으로 변환. 결정 경계(decision boundary)는 $z = 0$인 초평면이 된다.

**핵심 논문:**
- Berkson, J. (1944). "Application of the Logistic Function to Bio-Assay." *JASA*, 39(227), 357-365.
  - DOI: [10.1080/01621459.1944.10500699](https://doi.org/10.1080/01621459.1944.10500699)
  - "logit"이라는 용어를 최초로 사용
- Cox, D. R. (1958). "The Regression Analysis of Binary Sequences." *JRSS-B*, 20(2), 215-242.
  - DOI: [10.1111/j.2517-6161.1958.tb00292.x](https://doi.org/10.1111/j.2517-6161.1958.tb00292.x)
  - 현대적 로지스틱 회귀의 이론적 기초 확립

**구현:**
- [`from_scratch.py`](03_Logistic_Regression/from_scratch.py) — NumPy만 사용한 로지스틱 회귀 구현
- [`with_sklearn.py`](03_Logistic_Regression/with_sklearn.py) — scikit-learn LogisticRegression 사용

---

## 04. Stepwise Regression

**단계적 회귀**

통계적 유의성 기준(F-test)으로 변수를 반복적으로 추가/제거하여 모델을 선택하는 방법.

### 알고리즘 (Forward Selection)

```
1. 빈 모델로 시작 (intercept만 포함)
2. 남은 변수 중 하나를 추가했을 때 가장 큰 F-statistic을 보이는 변수를 찾는다
3. 해당 변수의 p-value < significance_level 이면 모델에 추가
4. 더 이상 유의미한 변수가 없을 때까지 2-3 반복
```

### 부분 F-검정 (Partial F-test)

변수 하나를 추가했을 때의 유의성을 판단:

$$F = \frac{(\text{RSS}_{\text{reduced}} - \text{RSS}_{\text{full}}) / (df_{\text{full}} - df_{\text{reduced}})}{\text{RSS}_{\text{full}} / (n - df_{\text{full}} - 1)}$$

- $\text{RSS}_{\text{reduced}}$: 변수 추가 전 잔차 제곱합
- $\text{RSS}_{\text{full}}$: 변수 추가 후 잔차 제곱합

> **직관**: 변수를 하나씩 추가하면서 "이 변수가 모델에 통계적으로 유의미한 기여를 하는가?"를 F-test로 검증. 탐욕적(greedy) 알고리즘이므로 전역 최적을 보장하지는 않는다.

**핵심 논문:**
- Efroymson, M. A. (1960). "Multiple Regression Analysis." In Ralston, A. & Wilf, H. S. (Eds.), *Mathematical Methods for Digital Computers*, Vol. 1, pp. 191-203. Wiley, New York.

**구현:**
- [`from_scratch.py`](04_Stepwise_Regression/from_scratch.py) — NumPy/SciPy로 구현한 단계적 회귀
- [`with_sklearn.py`](04_Stepwise_Regression/with_sklearn.py) — scikit-learn 기반 변수 선택 구현

---

## 05. Ridge Regression

**릿지 회귀 (L2 정규화)**

OLS에 L2 페널티(계수의 제곱합)를 추가하여 다중공선성 문제를 해결. 약간의 편향을 허용하는 대신 분산을 크게 줄임.

### 목적함수

OLS 목적함수에 L2 페널티를 추가:

$$\boxed{\min_\beta \; \underbrace{\|y - X\beta\|^2}_{\text{RSS}} + \underbrace{\lambda \|\beta\|_2^2}_{\text{L2 penalty}} = \min_\beta \sum_{i=1}^{n}(y_i - \hat{y}_i)^2 + \lambda\sum_{j=1}^{p}\beta_j^2}$$

### 풀이 (정규방정식)

$$\frac{\partial}{\partial \beta}\left[\|y - X\beta\|^2 + \lambda\|\beta\|^2\right] = -2X^T(y-X\beta) + 2\lambda\beta = 0$$

$$\boxed{\hat{\beta}_{\text{ridge}} = (X^TX + \lambda I)^{-1}X^Ty}$$

### OLS와의 비교

| | OLS | Ridge |
|---|-----|-------|
| 해 | $(X^TX)^{-1}X^Ty$ | $(X^TX + \lambda I)^{-1}X^Ty$ |
| 다중공선성 | $X^TX$ 역행렬 불안정 | $\lambda I$ 추가로 항상 역행렬 존재 |
| 편향(bias) | 없음 (unbiased) | 있음 (biased) |
| 분산(variance) | 높을 수 있음 | 낮음 |

> **직관**: $\lambda I$를 더함으로써 $X^TX$의 대각 원소를 키워 역행렬을 안정화. $\lambda \to 0$이면 OLS, $\lambda \to \infty$이면 모든 계수가 0에 수렴. 계수를 0 **근처로** 축소하지만, 정확히 0으로 만들지는 않는다.

**핵심 논문:**
- Hoerl, A. E. & Kennard, R. W. (1970). "Ridge Regression: Biased Estimation for Nonorthogonal Problems." *Technometrics*, 12(1), 55-67.
  - DOI: [10.1080/00401706.1970.10488634](https://doi.org/10.1080/00401706.1970.10488634)
- Hoerl, A. E. & Kennard, R. W. (1970). "Ridge Regression: Applications to Nonorthogonal Problems." *Technometrics*, 12(1), 69-82.
  - DOI: [10.1080/00401706.1970.10488635](https://doi.org/10.1080/00401706.1970.10488635)

**구현:**
- [`from_scratch.py`](05_Ridge_Regression/from_scratch.py) — NumPy만 사용한 릿지 회귀 구현
- [`with_sklearn.py`](05_Ridge_Regression/with_sklearn.py) — scikit-learn Ridge 사용

---

## 06. Bayesian Linear Regression

**베이지안 선형 회귀**

회귀 계수에 사전 분포를 부여하고, 데이터를 관찰한 후 사후 분포를 계산. 점 추정이 아닌 불확실성을 정량화.

### 베이즈 정리

$$\underbrace{p(w|X,y)}_{\text{posterior}} \propto \underbrace{p(y|X,w)}_{\text{likelihood}} \cdot \underbrace{p(w)}_{\text{prior}}$$

### 구체적 설정 (Conjugate Prior)

**사전 분포** (가우시안):

$$p(w) = \mathcal{N}(w \;|\; m_0, S_0), \quad \text{보통 } m_0 = 0, \; S_0 = \alpha^{-1}I$$

**우도** (가우시안 노이즈):

$$p(y|X,w) = \mathcal{N}(y \;|\; Xw, \;\sigma^2 I), \quad \beta = 1/\sigma^2 \text{ (noise precision)}$$

**사후 분포** (가우시안 — conjugate이므로):

$$\boxed{p(w|X,y) = \mathcal{N}(w \;|\; m_n, S_n)}$$

$$S_n = \left(S_0^{-1} + \beta X^TX\right)^{-1}$$

$$m_n = S_n\left(S_0^{-1}m_0 + \beta X^Ty\right)$$

### 예측 분포

새 입력 $x_*$에 대한 예측도 분포로 나온다:

$$p(y_*|x_*, X, y) = \mathcal{N}\left(m_n^T\phi(x_*), \;\; \frac{1}{\beta} + \phi(x_*)^T S_n \phi(x_*)\right)$$

- 첫째 항 ($1/\beta$): 데이터 자체의 노이즈
- 둘째 항 ($\phi^T S_n \phi$): 모델 파라미터의 불확실성 (데이터가 적은 영역에서 커짐)

> **직관**: Ridge가 점 추정 하나를 주는 반면, Bayesian LR은 "가중치가 이 범위에 있을 확률이 95%"와 같은 불확실성 정보를 제공. 데이터가 많아질수록 사후 분포가 좁아지며 OLS에 수렴한다.

**핵심 논문:**
- Lindley, D. V. & Smith, A. F. M. (1972). "Bayes Estimates for the Linear Model." *JRSS-B*, 34(1), 1-41.
  - DOI: [10.1111/j.2517-6161.1972.tb00885.x](https://doi.org/10.1111/j.2517-6161.1972.tb00885.x)
  - 계층적 베이지안 선형 회귀 모델링의 이론적 프레임워크 확립

**구현:**
- [`from_scratch.py`](06_Bayesian_Linear_Regression/from_scratch.py) — NumPy만 사용한 베이지안 선형 회귀 구현
- [`with_sklearn.py`](06_Bayesian_Linear_Regression/with_sklearn.py) — scikit-learn BayesianRidge 사용

---

## 07. LASSO

**Least Absolute Shrinkage and Selection Operator (L1 정규화)**

L1 페널티(계수의 절대값 합)를 사용하여 일부 계수를 정확히 0으로 만듦. 변수 선택과 정규화를 동시에 수행.

### 목적함수

$$\boxed{\min_\beta \; \frac{1}{2n}\|y - X\beta\|^2 + \alpha\sum_{j=1}^{p}|\beta_j|}$$

### 왜 L1은 계수를 정확히 0으로 만드는가?

L2(Ridge)의 페널티 영역은 원(circle)이고, L1(LASSO)의 페널티 영역은 마름모(diamond)다.
등고선(RSS contour)이 마름모의 **꼭짓점**에서 만날 확률이 높으며, 꼭짓점은 좌표축 위에 있으므로 해당 좌표의 계수가 정확히 0이 된다.

### 풀이 (Coordinate Descent)

닫힌 해가 없으므로 좌표 하강법으로 반복 최적화. 한 번에 변수 하나씩 업데이트:

$$\hat{\beta}_j \leftarrow \frac{S\left(\rho_j, \;\alpha\right)}{\sum_{i} x_{ij}^2 / n}$$

여기서 **Soft Thresholding Operator**:

$$S(\rho, \alpha) = \begin{cases} \rho - \alpha & \text{if } \rho > \alpha \\ \rho + \alpha & \text{if } \rho < -\alpha \\ 0 & \text{if } |\rho| \leq \alpha \end{cases}$$

$$\rho_j = \frac{1}{n}x_j^T\left(y - \sum_{k \neq j}x_k\beta_k\right)$$

> **직관**: Ridge는 모든 계수를 작게 만들지만 LASSO는 불필요한 계수를 **완전히 제거**한다. 이것이 LASSO가 변수 선택(feature selection) 효과를 가지는 이유다.

**핵심 논문:**
- Tibshirani, R. (1996). "Regression Shrinkage and Selection Via the Lasso." *JRSS-B*, 58(1), 267-288.
  - DOI: [10.1111/j.2517-6161.1996.tb02080.x](https://doi.org/10.1111/j.2517-6161.1996.tb02080.x)

**구현:**
- [`from_scratch.py`](07_LASSO/from_scratch.py) — NumPy로 구현한 coordinate descent 기반 LASSO
- [`with_sklearn.py`](07_LASSO/with_sklearn.py) — scikit-learn Lasso 사용

---

## 08. Elastic Net

**엘라스틱 넷 (L1 + L2 정규화)**

LASSO의 L1과 Ridge의 L2 페널티를 결합. 상관된 변수들을 그룹으로 선택하는 "grouping effect" 제공.

### 목적함수

$$\boxed{\min_\beta \; \frac{1}{2n}\|y - X\beta\|^2 + \alpha \cdot r \sum_{j=1}^{p}|\beta_j| + \alpha \cdot \frac{(1-r)}{2}\sum_{j=1}^{p}\beta_j^2}$$

- $r$ = `l1_ratio` : L1과 L2의 비율
  - $r = 1$ → 순수 LASSO
  - $r = 0$ → 순수 Ridge

### 풀이 (Coordinate Descent)

LASSO와 동일한 coordinate descent이지만, 분모에 L2 항이 추가:

$$\hat{\beta}_j \leftarrow \frac{S\left(\rho_j, \;\alpha \cdot r\right)}{\sum_{i} x_{ij}^2/n \;+\; \alpha(1-r)}$$

### LASSO의 한계와 Elastic Net의 해결

| 문제 | LASSO | Elastic Net |
|------|-------|-------------|
| 상관된 변수 그룹 | 그룹 중 하나만 선택 | 그룹 전체를 함께 선택 (grouping effect) |
| $p > n$ (변수 > 샘플) | 최대 $n$개만 선택 가능 | 제한 없음 |
| 해의 안정성 | 불안정할 수 있음 | L2가 안정성 보장 |

> **직관**: LASSO의 변수 선택 능력 + Ridge의 안정성을 모두 취한 방법. 실무에서 상관된 변수가 많을 때 LASSO보다 더 좋은 성능을 보이는 경우가 많다.

**핵심 논문:**
- Zou, H. & Hastie, T. (2005). "Regularization and Variable Selection Via the Elastic Net." *JRSS-B*, 67(2), 301-320.
  - DOI: [10.1111/j.1467-9868.2005.00503.x](https://doi.org/10.1111/j.1467-9868.2005.00503.x)

**구현:**
- [`from_scratch.py`](08_Elastic_Net/from_scratch.py) — NumPy로 구현한 coordinate descent 기반 Elastic Net
- [`with_sklearn.py`](08_Elastic_Net/with_sklearn.py) — scikit-learn ElasticNet 사용
