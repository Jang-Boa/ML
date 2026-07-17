# Clustering Algorithms

클러스터링(비지도학습) 알고리즘들을 역사적 순서대로 정리합니다.
각 알고리즘마다 **from scratch** 구현과 **sklearn** 기반 구현을 포함합니다.

---

## 목차 (시간순)

| # | 알고리즘 | 연도 | 핵심 저자 |
|---|---------|------|----------|
| 01 | [K-Means](#01-k-means) | 1957 | Lloyd |
| 02 | [Hierarchical Clustering](#02-hierarchical-clustering) | 1963 | Ward |
| 03 | [GMM (Gaussian Mixture Model)](#03-gmm) | 1977 | Dempster et al. |
| 04 | [Mean Shift](#04-mean-shift) | 1975 | Fukunaga & Hostetler |
| 05 | [CART → K-Medoids (PAM)](#05-k-medoids) | 1987 | Kaufman & Rousseeuw |
| 06 | [DBSCAN](#06-dbscan) | 1996 | Ester et al. |
| 07 | [Spectral Clustering](#07-spectral-clustering) | 2001 | Ng et al. |
| 08 | [HDBSCAN](#08-hdbscan) | 2013 | Campello et al. |

---

## 01. K-Means

**K-평균 클러스터링**

데이터를 K개의 클러스터로 분할. 각 클러스터의 중심(centroid)과 데이터 간 거리의 제곱합을 최소화.

### 알고리즘 (Lloyd's Algorithm)

```
1. K개의 중심점을 랜덤으로 초기화
2. 반복:
   a. 할당: 각 점을 가장 가까운 중심에 배정
   b. 업데이트: 각 클러스터의 평균을 새 중심으로
3. 중심이 변하지 않으면 종료
```

### 목적함수 (WCSS)

$$\boxed{\min_{S} \sum_{k=1}^{K} \sum_{x \in S_k} \|x - \mu_k\|^2}$$

- $S_k$: k번째 클러스터
- $\mu_k = \frac{1}{|S_k|}\sum_{x \in S_k} x$: 클러스터 중심

> **직관**: 가장 간단하고 직관적인 클러스터링. 구형(spherical) 클러스터에 적합하지만, K를 미리 정해야 하고, 초기화에 민감하며, 비구형 구조를 잘 다루지 못한다.

**핵심 논문:**
- Lloyd, S. (1982). "Least Squares Quantization in PCM." *IEEE Trans. Information Theory*, 28(2), 129-137. (원래 1957년 벨 연구소 내부 문서)
  - DOI: [10.1109/TIT.1982.1056489](https://doi.org/10.1109/TIT.1982.1056489)

**구현:**
- [`from_scratch.py`](01_K-Means/from_scratch.py) — NumPy만 사용한 K-Means 구현
- [`with_sklearn.py`](01_K-Means/with_sklearn.py) — scikit-learn KMeans 사용

---

## 02. Hierarchical Clustering

**계층적 클러스터링 (Agglomerative)**

상향식(bottom-up)으로 가장 가까운 클러스터 쌍을 반복적으로 병합. 덴드로그램으로 계층 구조를 시각화.

### 알고리즘

```
1. 각 점을 개별 클러스터로 시작 (n개)
2. 반복:
   a. 가장 가까운 두 클러스터를 찾는다
   b. 두 클러스터를 병합
3. 원하는 클러스터 수가 될 때까지 반복
```

### 연결 기준 (Linkage)

| 이름 | 두 클러스터 간 거리 |
|------|-------------------|
| Single | $\min_{a \in A, b \in B} d(a, b)$ (최소) |
| Complete | $\max_{a \in A, b \in B} d(a, b)$ (최대) |
| Average | $\frac{1}{|A||B|}\sum_{a,b} d(a,b)$ (평균) |
| Ward | 병합 시 WCSS 증가량 최소화 |

> **직관**: K를 미리 정하지 않아도 되며, 덴드로그램을 통해 자연스러운 클러스터 수를 파악할 수 있다. 단, O(n³) 시간 복잡도로 대용량 데이터에는 부적합.

**핵심 논문:**
- Ward, J. H. (1963). "Hierarchical Grouping to Optimize an Objective Function." *JASA*, 58(301), 236-244.
  - DOI: [10.1080/01621459.1963.10500845](https://doi.org/10.1080/01621459.1963.10500845)

**구현:**
- [`from_scratch.py`](02_Hierarchical_Clustering/from_scratch.py) — NumPy만 사용한 agglomerative clustering
- [`with_sklearn.py`](02_Hierarchical_Clustering/with_sklearn.py) — scikit-learn + 덴드로그램 시각화

---

## 03. GMM

**Gaussian Mixture Model (가우시안 혼합 모델)**

데이터가 K개의 가우시안 분포의 혼합으로 생성되었다고 가정. EM 알고리즘으로 파라미터(평균, 공분산, 혼합 계수)를 추정.

### 모델

$$p(x) = \sum_{k=1}^{K} \pi_k \cdot \mathcal{N}(x \,|\, \mu_k, \Sigma_k)$$

### EM 알고리즘

**E-step** (Expectation): 소속 확률(responsibility) 계산

$$\gamma_{ik} = \frac{\pi_k \cdot \mathcal{N}(x_i | \mu_k, \Sigma_k)}{\sum_j \pi_j \cdot \mathcal{N}(x_i | \mu_j, \Sigma_j)}$$

**M-step** (Maximization): 파라미터 업데이트

$$\mu_k = \frac{\sum_i \gamma_{ik} x_i}{\sum_i \gamma_{ik}}, \quad \Sigma_k = \frac{\sum_i \gamma_{ik}(x_i - \mu_k)(x_i - \mu_k)^T}{\sum_i \gamma_{ik}}, \quad \pi_k = \frac{\sum_i \gamma_{ik}}{n}$$

> **직관**: K-Means의 확률적 확장. K-Means는 각 점이 하나의 클러스터에 "확실히" 속하지만, GMM은 "70% 확률로 A, 30% 확률로 B"처럼 **소프트 할당**을 제공. 타원형 클러스터도 잘 모델링.

**핵심 논문:**
- Dempster, A. P., Laird, N. M., & Rubin, D. B. (1977). "Maximum Likelihood from Incomplete Data via the EM Algorithm." *JRSS-B*, 39(1), 1-38.
  - DOI: [10.1111/j.2517-6161.1977.tb01600.x](https://doi.org/10.1111/j.2517-6161.1977.tb01600.x)

**구현:**
- [`from_scratch.py`](03_GMM/from_scratch.py) — NumPy + SciPy로 구현한 EM 기반 GMM
- [`with_sklearn.py`](03_GMM/with_sklearn.py) — scikit-learn GaussianMixture + 타원 시각화

---

## 04. Mean Shift

**평균 이동 클러스터링**

커널 밀도 추정(KDE)의 모드(mode, 최대 밀도 지점)를 찾아 클러스터링. 각 점을 밀도가 높은 방향으로 반복 이동.

### 알고리즘

$$\boxed{x \leftarrow \frac{\sum_{x_i \in N(x)} K(x_i - x) \cdot x_i}{\sum_{x_i \in N(x)} K(x_i - x)}}$$

- $K$: 커널 함수 (보통 가우시안)
- 가중 평균 방향으로 이동 = 밀도 증가 방향

> **직관**: K를 미리 정하지 않아도 자동으로 클러스터 수를 결정. 각 점이 "언덕"(밀도가 높은 곳)을 향해 올라가며, 같은 봉우리에 도달한 점들이 하나의 클러스터가 된다.

**핵심 논문:**
- Fukunaga, K. & Hostetler, L. (1975). "The Estimation of the Gradient of a Density Function." *IEEE Trans. Information Theory*, 21(1), 32-40.
- Comaniciu, D. & Meer, P. (2002). "Mean Shift: A Robust Approach Toward Feature Space Analysis." *IEEE TPAMI*, 24(5), 603-619.
  - DOI: [10.1109/34.1000236](https://doi.org/10.1109/34.1000236)

**구현:**
- [`from_scratch.py`](05_Mean_Shift/from_scratch.py) — NumPy만 사용한 Mean Shift 구현
- [`with_sklearn.py`](05_Mean_Shift/with_sklearn.py) — scikit-learn MeanShift + 자동 대역폭 추정

---

## 05. K-Medoids

**K-Medoids / PAM (Partitioning Around Medoids)**

K-Means와 유사하지만, 중심(centroid)이 아닌 실제 데이터 포인트(medoid)를 사용. 이상치에 더 강건.

### K-Means vs K-Medoids

| | K-Means | K-Medoids |
|---|---------|-----------|
| 중심 | centroid (평균, 가상의 점) | medoid (실제 데이터 포인트) |
| 거리 | L2 (유클리드) | 임의의 거리 함수 가능 |
| 이상치 | 민감 (평균이 끌려감) | 강건 (중앙값 효과) |
| 속도 | O(nKI) | O(n²K) (더 느림) |

### 알고리즘 (PAM)

$$\boxed{m_k^* = \arg\min_{x_i \in S_k} \sum_{x_j \in S_k} d(x_i, x_j)}$$

> **직관**: K-Means가 "평균"을 쓰듯, K-Medoids는 "중앙값"에 해당하는 실제 점을 사용. 극단적인 이상치가 있어도 중심이 크게 흔들리지 않는다.

**핵심 논문:**
- Kaufman, L. & Rousseeuw, P. J. (1987). "Clustering by Means of Medoids." In *Statistical Data Analysis Based on the L1-Norm*, pp. 405-416.

**구현:**
- [`from_scratch.py`](08_K-Medoids/from_scratch.py) — NumPy만 사용한 PAM 구현
- [`with_sklearn.py`](08_K-Medoids/with_sklearn.py) — sklearn-extra KMedoids + K-Means 비교

---

## 06. DBSCAN

**Density-Based Spatial Clustering of Applications with Noise**

밀도 기반 클러스터링. eps 반경 내 min_samples 이상의 이웃을 가진 점(core point)을 중심으로 클러스터를 확장. 노이즈를 자동 탐지.

### 점의 분류

| 유형 | 조건 |
|------|------|
| Core point | eps 반경 내 이웃 ≥ min_samples |
| Border point | Core point의 이웃이지만 자신은 core가 아님 |
| Noise | 어느 클러스터에도 속하지 않음 |

### 알고리즘

```
1. 모든 점을 미방문 상태로 초기화
2. 각 점에 대해:
   a. 이미 방문했으면 건너뜀
   b. eps 이웃 수 < min_samples → 노이즈로 표시
   c. eps 이웃 수 ≥ min_samples → 새 클러스터 시작, 이웃 확장
```

> **직관**: K-Means처럼 K를 정할 필요 없이 밀도가 높은 영역을 자동으로 클러스터로 인식. 비구형/비대칭 클러스터를 잘 찾으며, 노이즈를 자연스럽게 분리한다. 단, 밀도가 다른 클러스터는 어려울 수 있다.

**핵심 논문:**
- Ester, M., Kriegel, H.-P., Sander, J., & Xu, X. (1996). "A Density-Based Algorithm for Discovering Clusters in Large Spatial Databases with Noise." *KDD*, 226-231.

**구현:**
- [`from_scratch.py`](04_DBSCAN/from_scratch.py) — NumPy만 사용한 DBSCAN 구현
- [`with_sklearn.py`](04_DBSCAN/with_sklearn.py) — scikit-learn DBSCAN 사용

---

## 07. Spectral Clustering

**스펙트럴 클러스터링**

그래프 라플라시안의 고유벡터(spectral decomposition)를 사용하여 데이터를 저차원으로 변환 후 K-Means 적용. 비선형 구조(동심원, 반달 등)에 강력.

### 알고리즘

```
1. 유사도 행렬 W 구성 (RBF 커널)
2. 그래프 라플라시안 L = D - W (또는 정규화 버전)
3. L의 가장 작은 k개 고유벡터 추출
4. 고유벡터 공간에서 K-Means 수행
```

### 핵심 수식

$$L_{\text{sym}} = I - D^{-1/2} W D^{-1/2}$$

> **직관**: 데이터를 그래프로 보고, "그래프를 가장 적은 간선을 끊어서 k개로 나누는" 문제. K-Means가 실패하는 동심원 같은 구조도 잘 분리한다.

**핵심 논문:**
- Ng, A. Y., Jordan, M. I., & Weiss, Y. (2001). "On Spectral Clustering: Analysis and an Algorithm." *NIPS*, 849-856.

**구현:**
- [`from_scratch.py`](06_Spectral_Clustering/from_scratch.py) — NumPy만 사용한 Spectral Clustering
- [`with_sklearn.py`](06_Spectral_Clustering/with_sklearn.py) — scikit-learn SpectralClustering + K-Means 비교

---

## 08. HDBSCAN

**Hierarchical DBSCAN**

DBSCAN의 계층적 확장. eps를 자동으로 결정하며, 다양한 밀도의 클러스터를 동시에 탐지.

### DBSCAN vs HDBSCAN

| | DBSCAN | HDBSCAN |
|---|--------|---------|
| eps | 수동 설정 | 자동 (불필요) |
| 밀도 변화 | 균일 밀도 가정 | 다양한 밀도 처리 |
| 출력 | flat clustering | 계층적 + flat |

### 핵심 아이디어

1. **Core Distance**: k번째 이웃까지의 거리
2. **Mutual Reachability Distance**: $d_{\text{mreach}}(a,b) = \max(\text{core}(a), \text{core}(b), d(a,b))$
3. Mutual Reachability Distance로 **MST** 구성
4. MST에서 **계층적으로** 클러스터 추출

> **직관**: DBSCAN이 "단일 밀도 기준"을 쓰는 반면, HDBSCAN은 "모든 가능한 밀도 기준"을 탐색하여 가장 안정적인 클러스터를 자동으로 찾는다. 실무에서 DBSCAN보다 훨씬 쓰기 쉽다.

**핵심 논문:**
- Campello, R. J. G. B., Moulavi, D., & Sander, J. (2013). "Density-Based Clustering Based on Hierarchical Density Estimates." *PAKDD*, 160-172.
  - DOI: [10.1007/978-3-642-37456-2_14](https://doi.org/10.1007/978-3-642-37456-2_14)

**구현:**
- [`from_scratch.py`](07_HDBSCAN/from_scratch.py) — NumPy만 사용한 HDBSCAN (간소화 버전)
- [`with_sklearn.py`](07_HDBSCAN/with_sklearn.py) — sklearn/hdbscan 라이브러리 사용
