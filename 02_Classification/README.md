# Classification Algorithms

분류(Classification) 알고리즘들을 역사적 순서대로 정리합니다.
각 알고리즘마다 **from scratch** 구현과 **sklearn/pytorch** 기반 구현을 포함합니다.

---

## 목차 (시간순)

| # | 알고리즘 | 연도 | 핵심 저자 |
|---|---------|------|----------|
| 01 | [LDA (Linear Discriminant Analysis)](#01-lda) | 1936 | Fisher |
| 02 | [KNN (K-Nearest Neighbors)](#02-knn) | 1951 | Fix & Hodges |
| 03 | [Naive Bayes](#03-naive-bayes) | 1960s | — |
| 04 | [Decision Tree (CART)](#04-decision-tree) | 1984 | Breiman et al. |
| 05 | [SVM (Support Vector Machine)](#05-svm) | 1995 | Vapnik & Cortes |
| 06 | [AdaBoost](#06-adaboost) | 1997 | Freund & Schapire |
| 07 | [Random Forest](#07-random-forest) | 2001 | Breiman |
| 08 | [Gradient Boosting / XGBoost](#08-gradient-boosting) | 2001/2016 | Friedman, Chen & Guestrin |

---

## 01. LDA

**Linear Discriminant Analysis (선형 판별 분석)**

클래스 간 분산(between-class)을 최대화하고 클래스 내 분산(within-class)을 최소화하는 투영 방향을 찾는다.

### 모델

데이터를 저차원으로 투영하여 클래스를 최대한 분리:

$$w^* = \arg\max_w \frac{w^T S_B w}{w^T S_W w}$$

- $S_B$ (Between-class scatter): 클래스 평균 간의 분산
- $S_W$ (Within-class scatter): 각 클래스 내부의 분산

### 풀이

일반화 고유값 문제로 변환:

$$S_W^{-1} S_B w = \lambda w$$

$$S_B = \sum_{c=1}^{K} n_c (\mu_c - \mu)(\mu_c - \mu)^T$$

$$S_W = \sum_{c=1}^{K} \sum_{x \in C_c} (x - \mu_c)(x - \mu_c)^T$$

$$\boxed{w^* = S_W^{-1}(\mu_1 - \mu_2) \quad \text{(이진 분류의 경우)}}$$

> **직관**: 데이터를 1차원(또는 저차원)에 투영했을 때, 두 클래스의 평균이 최대한 멀리 떨어지면서 각 클래스 내부는 최대한 밀집되도록 하는 방향을 찾는 것. PCA가 분산을 최대화한다면, LDA는 "클래스 분리"를 최대화한다.

**핵심 논문:**
- Fisher, R. A. (1936). "The Use of Multiple Measurements in Taxonomic Problems." *Annals of Eugenics*, 7(2), 179-188.
  - DOI: [10.1111/j.1469-1809.1936.tb02137.x](https://doi.org/10.1111/j.1469-1809.1936.tb02137.x)
  - 붓꽃(Iris) 데이터셋을 사용한 최초의 판별 분석

**구현:**
- [`from_scratch.py`](01_LDA/from_scratch.py) — NumPy만 사용한 LDA 구현
- [`with_sklearn.py`](01_LDA/with_sklearn.py) — scikit-learn LinearDiscriminantAnalysis 사용

---

## 02. KNN

**K-Nearest Neighbors (K-최근접 이웃)**

새로운 데이터를 가장 가까운 K개의 이웃이 속한 클래스로 분류. 학습 단계가 없는(lazy learning) 비모수적 방법.

### 알고리즘

```
1. 새로운 점 x가 주어지면
2. 훈련 데이터에서 x와의 거리가 가장 가까운 K개의 점을 찾는다
3. K개의 이웃 중 가장 많은 클래스로 x를 분류한다 (다수결 투표)
```

### 거리 함수

유클리드 거리 (가장 일반적):

$$d(x, x') = \sqrt{\sum_{i=1}^{p} (x_i - x'_i)^2}$$

기타: 맨하탄 거리 ($\sum|x_i - x'_i|$), 민코프스키 거리, 코사인 유사도 등.

### K의 선택

- K가 **작으면**: 결정 경계가 복잡 → 과적합 위험
- K가 **크면**: 결정 경계가 부드러움 → 과소적합 위험
- 일반적으로 K는 홀수로 설정 (동률 방지)

> **직관**: "가까이 있는 것들은 비슷한 클래스일 것이다"라는 단순한 가정. 모델을 학습하지 않고 데이터를 그대로 저장하므로 예측 시 계산이 많지만, 비선형 결정 경계를 자연스럽게 만들 수 있다.

**핵심 논문:**
- Fix, E. & Hodges, J. L. (1951). "Discriminatory Analysis. Nonparametric Discrimination: Consistency Properties." *USAF School of Aviation Medicine*, Technical Report 4, Project 21-49-004.
- Cover, T. & Hart, P. (1967). "Nearest Neighbor Pattern Classification." *IEEE Trans. Information Theory*, 13(1), 21-27.
  - DOI: [10.1109/TIT.1967.1053964](https://doi.org/10.1109/TIT.1967.1053964)

**구현:**
- [`from_scratch.py`](02_KNN/from_scratch.py) — NumPy만 사용한 KNN 구현
- [`with_sklearn.py`](02_KNN/with_sklearn.py) — scikit-learn KNeighborsClassifier 사용

---

## 03. Naive Bayes

**가우시안 나이브 베이즈**

베이즈 정리에 기반하여, 각 특성이 **조건부 독립**이라는 (naive한) 가정 하에 사후 확률을 계산하여 분류.

### 모델

$$P(C_k | x) = \frac{P(x | C_k) \cdot P(C_k)}{P(x)} \propto P(x | C_k) \cdot P(C_k)$$

**Naive 가정** (조건부 독립):

$$P(x | C_k) = \prod_{j=1}^{p} P(x_j | C_k)$$

### 가우시안 Naive Bayes

각 특성이 클래스별로 정규분포를 따른다고 가정:

$$P(x_j | C_k) = \frac{1}{\sqrt{2\pi\sigma_{kj}^2}} \exp\left(-\frac{(x_j - \mu_{kj})^2}{2\sigma_{kj}^2}\right)$$

### 분류 규칙

$$\boxed{\hat{y} = \arg\max_{C_k} \left[\log P(C_k) + \sum_{j=1}^{p} \log P(x_j | C_k)\right]}$$

> **직관**: "독립 가정"이 현실에서는 거의 성립하지 않지만, 놀랍게도 실전에서 잘 작동한다. 특히 텍스트 분류(스팸 필터링)에서 매우 효과적. 학습과 예측 모두 매우 빠르다.

**핵심 논문:**
- Bayes, T. (1763). "An Essay towards Solving a Problem in the Doctrine of Chances." *Phil. Trans. Royal Society*, 53, 370-418.
- Maron, M. E. (1961). "Automatic Indexing: An Experimental Inquiry." *JACM*, 8(3), 404-417.
  - DOI: [10.1145/321075.321084](https://doi.org/10.1145/321075.321084)

**구현:**
- [`from_scratch.py`](03_Naive_Bayes/from_scratch.py) — NumPy만 사용한 가우시안 NB 구현
- [`with_sklearn.py`](03_Naive_Bayes/with_sklearn.py) — scikit-learn GaussianNB 사용

---

## 04. Decision Tree

**결정 트리 (CART: Classification and Regression Trees)**

데이터를 재귀적으로 이진 분할하여 트리 구조의 분류 규칙을 생성. 각 노드에서 불순도를 최대로 줄이는 분할을 선택.

### 알고리즘

```
1. 루트 노드에서 시작 (전체 데이터)
2. 모든 특성, 모든 임계값에 대해 분할 후 불순도 감소를 계산
3. 가장 큰 불순도 감소를 주는 (특성, 임계값) 쌍으로 분할
4. 종료 조건(순수 노드, 최대 깊이 등)을 만족할 때까지 재귀
```

### 불순도 척도

**Gini 불순도** (CART):

$$\text{Gini}(t) = 1 - \sum_{k=1}^{K} p_k^2$$

**정보 엔트로피** (ID3/C4.5):

$$H(t) = -\sum_{k=1}^{K} p_k \log_2 p_k$$

### 정보 이득 (Information Gain)

$$\boxed{IG = H(\text{parent}) - \frac{n_L}{n} H(\text{left}) - \frac{n_R}{n} H(\text{right})}$$

> **직관**: "예/아니오" 질문의 연속으로 분류하는 플로우차트. 해석이 매우 쉽지만 (white box model), 단일 트리는 과적합되기 쉽다. 이것이 앙상블(Random Forest, Boosting)이 필요한 이유.

**핵심 논문:**
- Breiman, L., Friedman, J. H., Olshen, R. A., & Stone, C. J. (1984). *Classification and Regression Trees*. Wadsworth & Brooks/Cole.
- Quinlan, J. R. (1986). "Induction of Decision Trees." *Machine Learning*, 1(1), 81-106.
  - DOI: [10.1007/BF00116251](https://doi.org/10.1007/BF00116251)

**구현:**
- [`from_scratch.py`](04_Decision_Tree/from_scratch.py) — NumPy만 사용한 CART 구현
- [`with_sklearn.py`](04_Decision_Tree/with_sklearn.py) — scikit-learn DecisionTreeClassifier 사용

---

## 05. SVM

**Support Vector Machine (서포트 벡터 머신)**

클래스 간 마진(margin)을 최대화하는 최적의 결정 초평면을 찾는다. 커널 트릭으로 비선형 분류도 가능.

### 모델 (선형 SVM)

결정 함수:

$$f(x) = w^T x + b$$

분류 규칙: $\hat{y} = \text{sign}(f(x))$

### 목적함수 (Hinge Loss)

$$\boxed{\min_{w,b} \; \frac{1}{2}\|w\|^2 + C \sum_{i=1}^{n} \max(0, 1 - y_i(w^T x_i + b))}$$

- $\frac{1}{2}\|w\|^2$: 마진 최대화 (= $\|w\|$ 최소화)
- $\max(0, 1 - y_i f(x_i))$: Hinge loss (마진 위반 페널티)
- $C$: 정규화 파라미터 (마진 vs 분류 오류 트레이드오프)

### 커널 트릭

비선형 분류를 위해 입력을 고차원으로 매핑:

$$K(x_i, x_j) = \phi(x_i)^T \phi(x_j)$$

| 커널 | 수식 |
|------|------|
| Linear | $x_i^T x_j$ |
| RBF | $\exp(-\gamma\|x_i - x_j\|^2)$ |
| Polynomial | $(x_i^T x_j + r)^d$ |

> **직관**: 두 클래스 사이에 가장 넓은 "도로"(마진)를 놓는 결정 경계를 찾는 것. 도로 가장자리에 있는 점들이 "서포트 벡터"이며, 이 점들만이 결정 경계를 결정한다. 커널 트릭으로 데이터를 고차원에서 선형 분리 가능하게 만든다.

**핵심 논문:**
- Cortes, C. & Vapnik, V. (1995). "Support-Vector Networks." *Machine Learning*, 20(3), 273-297.
  - DOI: [10.1007/BF00994018](https://doi.org/10.1007/BF00994018)
- Boser, B. E., Guyon, I. M., & Vapnik, V. N. (1992). "A Training Algorithm for Optimal Margin Classifiers." *COLT*, 144-152.
  - DOI: [10.1145/130385.130401](https://doi.org/10.1145/130385.130401)

**구현:**
- [`from_scratch.py`](05_SVM/from_scratch.py) — NumPy만 사용한 선형 SVM 구현 (Hinge Loss + SGD)
- [`with_sklearn.py`](05_SVM/with_sklearn.py) — scikit-learn SVC 사용 (linear + RBF 커널 비교)

---

## 06. AdaBoost

**Adaptive Boosting**

약한 분류기(Decision Stump)를 순차적으로 학습하되, 이전 단계에서 잘못 분류한 샘플에 더 높은 가중치를 부여. 약한 분류기들을 가중 결합하여 강한 분류기를 만든다.

### 알고리즘

```
1. 샘플 가중치 초기화: w_i = 1/n
2. t = 1, ..., T:
   a. 가중치 w에 따라 약한 분류기 h_t 학습
   b. 가중 오류율 계산: ε_t = Σ w_i · I(h_t(x_i) ≠ y_i)
   c. 분류기 가중치: α_t = 0.5 · ln((1-ε_t)/ε_t)
   d. 샘플 가중치 업데이트: w_i ← w_i · exp(-α_t · y_i · h_t(x_i))
   e. 가중치 정규화
3. 최종 분류기: H(x) = sign(Σ α_t · h_t(x))
```

### 핵심 수식

분류기 가중치 (오류율이 낮을수록 높은 가중치):

$$\boxed{\alpha_t = \frac{1}{2} \ln \frac{1 - \varepsilon_t}{\varepsilon_t}}$$

샘플 가중치 업데이트 (잘못 분류된 샘플의 가중치 증가):

$$w_i^{(t+1)} = w_i^{(t)} \cdot e^{-\alpha_t y_i h_t(x_i)}$$

> **직관**: 처음엔 모든 데이터를 동등하게 봄. 첫 분류기가 틀린 데이터를 "강조"하고, 다음 분류기는 이 어려운 데이터에 집중. 이를 반복하면 각 분류기가 서로 다른 "어려운 부분"을 담당하게 되어, 합치면 강력한 분류기가 된다.

**핵심 논문:**
- Freund, Y. & Schapire, R. E. (1997). "A Decision-Theoretic Generalization of On-Line Learning and an Application to Boosting." *JCSS*, 55(1), 119-139.
  - DOI: [10.1006/jcss.1997.1504](https://doi.org/10.1006/jcss.1997.1504)

**구현:**
- [`from_scratch.py`](06_AdaBoost/from_scratch.py) — NumPy만 사용한 AdaBoost 구현 (Decision Stump)
- [`with_sklearn.py`](06_AdaBoost/with_sklearn.py) — scikit-learn AdaBoostClassifier 사용

---

## 07. Random Forest

**랜덤 포레스트**

배깅(Bootstrap Aggregating) + 무작위 특성 선택으로 다수의 결정 트리를 학습하고, 다수결 투표로 분류. 개별 트리의 과적합을 앙상블로 해소.

### 알고리즘

```
1. b = 1, ..., B (트리 개수):
   a. 훈련 데이터에서 부트스트랩 샘플 추출 (복원 추출)
   b. 각 분할에서 전체 p개 특성 중 m개를 무작위 선택 (보통 m = √p)
   c. 선택된 m개 특성 중 최적 분할로 결정 트리 성장
2. 예측: 모든 트리의 다수결 투표
```

### 핵심 아이디어

| 기법 | 효과 |
|------|------|
| 부트스트랩 (배깅) | 각 트리가 다른 데이터로 학습 → 분산 감소 |
| 무작위 특성 선택 | 트리 간 상관관계 감소 → 앙상블 효과 극대화 |

### OOB (Out-of-Bag) Error

부트스트랩에서 선택되지 않은 약 37%의 샘플로 검증 → 별도의 검증 세트 불필요.

$$\boxed{\hat{y}(x) = \text{majority vote}\{h_1(x), h_2(x), \ldots, h_B(x)\}}$$

> **직관**: 한 명의 전문가(단일 트리)보다 100명의 다양한 의견(앙상블)이 더 정확하다. 각 트리가 데이터와 특성을 다르게 보기 때문에, 개별 트리의 실수가 서로 상쇄된다.

**핵심 논문:**
- Breiman, L. (2001). "Random Forests." *Machine Learning*, 45(1), 5-32.
  - DOI: [10.1023/A:1010933404324](https://doi.org/10.1023/A:1010933404324)

**구현:**
- [`from_scratch.py`](07_Random_Forest/from_scratch.py) — NumPy만 사용한 Random Forest 구현
- [`with_sklearn.py`](07_Random_Forest/with_sklearn.py) — scikit-learn RandomForestClassifier 사용

---

## 08. Gradient Boosting

**경사 부스팅 / XGBoost**

각 단계에서 이전 모델의 잔차(pseudo-residuals)에 대해 새로운 트리를 학습. 손실 함수의 그래디언트를 따라 순차적으로 모델을 개선.

### 알고리즘 (이진 분류)

```
1. 초기 예측: F_0(x) = log(p/(1-p)), p = mean(y)
2. m = 1, ..., M:
   a. Pseudo-residuals 계산: r_i = y_i - σ(F_{m-1}(x_i))
   b. 잔차에 대한 회귀 트리 h_m 학습
   c. 모델 업데이트: F_m(x) = F_{m-1}(x) + η · h_m(x)
3. 최종 예측: ŷ = σ(F_M(x))
```

### 핵심 수식

Log Loss (이진 분류의 손실 함수):

$$L(y, F) = -\left[y \log(\sigma(F)) + (1-y)\log(1-\sigma(F))\right]$$

Pseudo-residuals (음의 그래디언트):

$$\boxed{r_i = -\frac{\partial L(y_i, F(x_i))}{\partial F(x_i)} = y_i - \sigma(F(x_i))}$$

모델 업데이트:

$$F_m(x) = F_{m-1}(x) + \eta \cdot h_m(x)$$

### AdaBoost vs Gradient Boosting vs XGBoost

| | AdaBoost | Gradient Boosting | XGBoost |
|---|---------|-------------------|---------|
| 접근 | 샘플 재가중치 | 잔차에 대한 회귀 | GB + 정규화 + 병렬화 |
| 손실 함수 | 지수 손실 | 임의의 미분 가능 손실 | 2차 근사 + L1/L2 정규화 |
| 속도 | 보통 | 보통 | 빠름 (병렬 + 캐시 최적화) |

> **직관**: 시험을 보고 틀린 문제만 다시 풀기를 반복하는 것과 비슷. AdaBoost가 "틀린 문제에 집중"한다면, Gradient Boosting은 "얼마나 틀렸는지(잔차)"를 직접 모델링. XGBoost는 여기에 정규화와 시스템 최적화를 추가하여 실무 최강의 모델이 되었다.

**핵심 논문:**
- Friedman, J. H. (2001). "Greedy Function Approximation: A Gradient Boosting Machine." *Annals of Statistics*, 29(5), 1189-1232.
  - DOI: [10.1214/aos/1013203451](https://doi.org/10.1214/aos/1013203451)
- Chen, T. & Guestrin, C. (2016). "XGBoost: A Scalable Tree Boosting System." *KDD*, 785-794.
  - DOI: [10.1145/2939672.2939785](https://doi.org/10.1145/2939672.2939785)

**구현:**
- [`from_scratch.py`](08_Gradient_Boosting/from_scratch.py) — NumPy만 사용한 Gradient Boosting 구현
- [`with_sklearn.py`](08_Gradient_Boosting/with_sklearn.py) — scikit-learn GradientBoostingClassifier + XGBoost 비교
