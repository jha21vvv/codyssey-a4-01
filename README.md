# NumPy 기반 TF-IDF 문서 검색 및 분류 시스템 (`codyssey-a4-01`)

순수 **NumPy**만으로 TF-IDF 행렬 계산과 코사인 유사도 문서 검색 엔진을 직접 구현하고, Scikit-learn `TfidfVectorizer`와의 수치적 동일성(`1e-6` 이내)을 검증한 뒤, 20 Newsgroups 4개 카테고리 문서 분류 실험을 통해 BoW(Bag of Words) 방식의 가능성과 한계를 분석한 프로젝트입니다.

---

## 1. 구현 요약

### 1-1. 데이터셋 및 전처리 파이프라인 (`src/data_loader.py`, `src/preprocessor.py`)
* **데이터셋**: Scikit-learn 내장 **20 Newsgroups** 4개 카테고리 (`comp.graphics`, `rec.sport.baseball`, `sci.med`, `sci.space`)
  * `remove=('headers', 'footers', 'quotes')`를 적용해 이메일 헤더(`From:`, `Organization:`) 등 메타데이터를 외워서 맞히는 지름길 학습(Shortcut Learning)을 원천 차단했습니다.
  * 결측치 및 20자 미만 빈 문서를 제거한 최종 **3,799건**(카테고리별 약 942~955건, 균형 분포)을 사용했습니다.
* **전처리 설계 기준과 근거**:
  1. **소문자 변환(`lower()`)**: `NASA`와 `nasa`, 문장 첫 단어 `Space`와 `space`가 서로 다른 차원으로 분리되어 희소성(Sparsity)이 악화되는 것을 방지합니다.
  2. **URL · 이메일 · 숫자 · 특수문자 제거**: `https://...`, `user@domain.com`, 기호(`>`, `:`, `-`)는 주제 분류보다는 작성자 서식·인용 노이즈에 가까우므로 정규식(`[^a-z\s]`)으로 제거했습니다.
  3. **토큰화 및 최소 길이 필터(`min_token_len=2`)**: 영어 공백/정규식 기반 토큰화를 적용하고 의미가 없는 1글자 알파벳 잔여물(`a`, `s`, `t` 등)을 제거했습니다.
  4. **불용어(Stopwords) 제거**: 문법적 기능어(`the`, `and`, `is`)와 뉴스그룹 공통 구어체(`would`, `could`, `also`, `thing`, `edu`, `com`)를 자체 정의 불용어 사전에 등록해 제거함으로써 오프라인 100% 재현성을 확보했습니다.
  5. **어휘 필터링(`min_df=5`, `max_df=0.85`)**: 5개 미만 문서에만 등장하는 오타·고유명사 노이즈를 제거하고, 85% 이상 문서에 등장하는 과도한 공통어를 제외해 어휘 크기 **8,046개**를 결정론적으로 확정했습니다.

![전체 시스템 아키텍처](diagrams/01_system_architecture.png)

### 1-2. NumPy TF-IDF 수식 및 구현 (`src/tfidf.py`)
핵심 행렬 연산은 외부 NLP 라이브러리 없이 **순수 NumPy**로 구현했습니다.

* **TF (Term Frequency)**: 문서 $d$ 내 단어 $t$의 출현 횟수 $\text{TF}(t, d)$
* **Smooth IDF (Inverse Document Frequency)**: 전체 문서 수 $N$, 단어 $t$가 등장한 문서 수 $\text{df}(t)$에 대해 0으로 나누는 오류를 방지하는 스무딩 적용
  $$\text{IDF}(t) = \ln\left(\frac{1 + N}{1 + \text{df}(t)}\right) + 1$$
* **TF-IDF 및 L2 정규화**: 문서 길이 편향을 제거하기 위해 각 문서 벡터 $\mathbf{v}_d$를 L2 노름으로 정규화
  $$\mathbf{v}_d = \text{TF}(d) \odot \text{IDF}, \qquad \hat{\mathbf{v}}_d = \frac{\mathbf{v}_d}{\|\mathbf{v}_d\|_2}$$

![TF-IDF 4단계 계산 파이프라인](diagrams/02_tfidf_math_pipeline.png)

### 1-3. 문서 검색 및 분류 시스템 (`src/search_engine.py`, `src/classifier.py`)
* **코사인 유사도 검색**: 쿼리를 학습된 `NumpyTfidfVectorizer`로 벡터화한 뒤, NumPy 행렬-벡터 내적(`doc_matrix @ q_vec / (doc_norms * q_norm)`)으로 전 문서와의 코사인 유사도를 계산하고, 동률 시 `doc_id` 오름차순 안정 정렬로 상위 5개 `(score, doc_id, text_snippet)`를 반환합니다.
* **문서 분류 실험**: Stratified 8:2 분할(`train=3,039`, `test=760`, `random_state=42`)을 수행하고, **Data Leakage 방지를 위해 `X_train`에만 `fit_transform`, `X_test`에는 `transform`만 적용**한 뒤 `LogisticRegression`과 `LinearSVC`를 비교 평가했습니다.

---

## 2. 검증 / 실험 결과

### 2-1. Scikit-learn `TfidfVectorizer` 검증 로그
재현성 확보를 위해 아래와 같이 동일한 하이퍼파라미터를 설정해 전수 비교했습니다.

| 검증 항목 | 설정 / 측정값 | 판정 |
| :--- | :--- | :--- |
| **비교 대상 sklearn 설정** | `analyzer=identity`, `lowercase=False`, `norm='l2'`, `use_idf=True`, `smooth_idf=True`, `sublinear_tf=False`, `min_df=5`, `max_df=0.85`, `max_features=None` | 동일 설정 |
| **행렬 크기 (`matrix_shape`)** | `[3799, 8046]` | 일치 (`True`) |
| **어휘 사전 일치 (`vocab_match`)** | 8,046개 토큰 인덱스 100% 일치 | 일치 (`True`) |
| **최대 절대 오차 (`max_abs_diff`)** | **`6.661e-16`** (허용 오차 `1.0e-06`) | **PASS** |
| **평균 절대 오차 (`mean_abs_diff`)** | **`6.428e-20`** | **PASS** |

### 2-2. 문서 분류 성능 지표 및 혼동 행렬

| 모델 | Accuracy | Macro-F1 | Weighted-F1 |
| :--- | :---: | :---: | :---: |
| **Logistic Regression** (기본선) | **0.9408** | **0.9407** | **0.9407** |
| **Linear SVM (`LinearSVC`)** | 0.9342 | 0.9340 | 0.9340 |

카테고리별 상세 성능 (Logistic Regression, Test 760건):

| 카테고리 | Precision | Recall | F1-Score | Support |
| :--- | :---: | :---: | :---: | :---: |
| `comp.graphics` | 0.9286 | 0.9579 | 0.9430 | 190 |
| `rec.sport.baseball` | 0.9330 | 0.9628 | 0.9476 | 188 |
| `sci.med` | 0.9622 | 0.9319 | 0.9468 | 191 |
| `sci.space` | 0.9405 | 0.9110 | 0.9255 | 191 |

![혼동 행렬](diagrams/04_confusion_matrix.png)
![분류 성능 벤치마크](diagrams/06_classification_metrics.png)

---

## 3. 한계와 개선 방향 (BoW 한계 및 오분류 분석)

![BoW 한계 비교](diagrams/05_bow_limitation_comparison.png)

### 3-1. 실제 오분류 문서 6건 심층 분석 (Logistic Regression Test Set)

| Doc ID | 실제 정답 | 모델 예측 | 스니펫 요약 | 오분류 원인 (BoW 한계 연결) |
| :---: | :---: | :---: | :--- | :--- |
| **272** | `sci.med` | `comp.graphics` | *"Think we can lose the sci.image.processing group from this thread..."* | **부정/의도 문맥 상실**: 글쓴이는 `image.processing` 그룹을 *빼자*고 말하지만, BoW는 어순과 문맥을 무시하고 `image`, `processing` 토큰의 높은 가중치만 보고 그래픽으로 오분류함. |
| **1786** | `sci.med` | `comp.graphics` | *"program called ROC ANALYZER... ROC curve analysis... FTP site?"* | **다의어 및 도메인 공유 어휘**: 의학 진단용 ROC 곡선 분석 글이지만 `program`, `curve`, `ftp`, `site`가 `comp.graphics` 학습 문서에 자주 나와 그래픽으로 오분류됨. |
| **1220** | `sci.med` | `comp.graphics` | *"conferences... echocardiography and cardiology+dopler... hawe no informatins"* | **OOV(희귀어·오타) 소실**: 핵심 의학 용어(`echocardiography`, `dopler`)와 오타(`informatins`)가 `min_df=5`에서 탈락해 일반 단어(`help`, `conferences`, `keywords`)만 남음. |
| **2929** | `comp.graphics` | `sci.med` | *"SIGKids Research Showcase Call for Participation... part of SIGGRAPH '93"* | **고유명사 OOV 및 일반어 편향**: `SIGKids`가 어휘에 없고 `research`, `participation`이 의학 논문에 빈번해 `sci.med`로 오분류됨. |
| **943** | `sci.space` | `sci.med` | *"Gee, I feel so ignorant now... Research, then post."* | **대화 스레드 문맥 부재**: 이전 글에 대한 짧은 댓글로 주제 키워드가 전혀 없고 `feel`, `research`만 남아 오분류됨. |
| **2112** | `sci.med` | `sci.space` | *"The graphics capabilities of the computers were very faked for movie audiences..."* | **주제 이탈(Off-topic) 및 표면 키워드 의존**: 의학 게시판 내 영화/컴퓨터 비유 잡담으로, 표면 단어만 보는 BoW는 원 주제를 파악하지 못함. |

### 3-2. 후속 개선 방향
1. **N-gram (Bi-gram / Tri-gram) 확장**: `"not good"`, `"ROC curve"`, `"space shuttle"` 같은 연속 구문 정보를 반영해 어순 상실 문제를 부분 완화할 수 있습니다.
2. **Subword / 분산 표현 (FastText, Word2Vec)**: `echocardiography`나 오타(`informatins`) 같은 OOV 단어도 문자 단위(Subword)나 의미 공간에서 유사 벡터로 처리할 수 있습니다.
3. **문맥 기반 임베딩 (BERT / Sentence-BERT)**: Self-Attention으로 주변 문맥을 동적으로 반영해 다의어(`image`, `curve`, `program`)와 부정 표현을 정확히 구분할 수 있습니다.
4. **1M+ 대규모 스케일 대응 아키텍처**: 현행 순수 NumPy Dense 행렬은 100만 건($V=100\text{K}$) 기준 ~800 GB 메모리가 필요하므로, 프로덕션 확장 시 **CSR 희소 저장소(~644 MB)** → **역색인 + Block-Max WAND(p95 ~25 ms)** → **HNSW/IVF-PQ ANN 하이브리드 검색** → **분산 샤딩(Scatter-Gather + Global IDF)** → **Kafka + LSM 세그먼트 증분 색인 및 `SGDClassifier.partial_fit()` 스트리밍 학습**으로 전환합니다. 상세 용량·지연 추정표는 [REPORT.md](REPORT.md) 섹션 4에 정리했습니다.

---

## 4. 설치 및 실행 방법 (필수)

### 환경 설치
```bash
pip install -r requirements.txt
```

### (안 A) CLI 실행 방법 및 예시 출력
```bash
# 특정 쿼리로 상위 5개 유사 문서 검색
python main.py --query "NASA space shuttle orbit" --topk 5

# 전체 파이프라인 실행 (TF-IDF 검증 + 검색 데모 + 분류 벤치마크)
python main.py --run-all
```
실제 출력 예시:
```text
[Search Query] "NASA space shuttle orbit" (Top-5)
--------------------------------------------------------------------
1. [score=0.4612 | doc_id=2602] Archive-name: space/schedule Last-modified: $Date: 93/04/01 14:39:23 $ SPACE SHUTTLE ANSWERS, LAUNCH SCHEDULES, TV COVERAGE...
2. [score=0.4533 | doc_id=1270] Archive-name: space/addresses Last-modified: $Date: 93/04/01 14:38:55 $ CONTACTING NASA, ESA, AND OTHER SPACE AGENCIES...
3. [score=0.4368 | doc_id=2089] Archive-name: space/controversy Last-modified: $Date: 93/04/01 14:39:06 $ CONTROVERSIAL QUESTIONS These issues periodically...
4. [score=0.3930 | doc_id=1832] Archive-name: space/intro Last-modified: $Date: 93/04/01 14:39:10 $ FREQUENTLY ASKED QUESTIONS ON SCI.SPACE/SCI.ASTRO...
5. [score=0.3918 | doc_id=1400] Ha! Watch me. It flies. It lands. It gets rebuilt. That's not what they told us back in the '70's...
```

### (안 B) Python 함수 API 호출 방법
```python
from main import search

# 시그니처: search(query: str, top_k: int = 5) -> List[Tuple[float, int, str]]
results = search("NASA space shuttle orbit", top_k=5)
for score, doc_id, text_snippet in results:
    print(f"[{score:.4f}] (doc_id={doc_id}) {text_snippet}")
```

---

## 5. 평가자용 원클릭 시각적 검증 러너 (`scripts/verify_requirements.py`)

평가자가 본 프로젝트의 모든 과제 요구사항(데이터 규모, NumPy TF-IDF 오차 `< 1e-6`, Top-5 검색, 분류 성능 및 오분류 수집, 단위 테스트 100% 통과, 다이어그램 상대경로 무결성)을 한 번에 검증할 수 있는 전용 러너를 제공합니다.

### 실행 명령어
```bash
python scripts/verify_requirements.py
```

### 시각적 콘솔 & JSON 검증 출력 예시
```text
====================================================================================
  CODYSSEY A4-01 EVALUATOR REQUIREMENT VERIFICATION REPORT
====================================================================================
ID      | STATUS | REQUIREMENT                          | DETAIL
------------------------------------------------------------------------------------
REQ-1   | PASS   | 데이터셋 규모 (>= 500문서, >= 2카테고리)     | 3799 docs, 4 categories
REQ-2   | PASS   | NumPy TF-IDF vs Sklearn 오차 (< 1e-6) | max_abs_diff=6.661e-16, vocab_match=True
REQ-3   | PASS   | 코사인 유사도 Top-5 검색 API 동작         | top1_score=0.4612, doc_id=2602
REQ-4   | PASS   | 분류 성능(LR/SVM) 및 오분류 >= 5건 수집    | LR Acc=0.9408 / SVM Acc=0.9342 / misclf=10
REQ-5   | PASS   | 초고속 단위 테스트 100% 통과              | OK (0.181s)
REQ-6   | PASS   | Matplotlib 다이어그램 생성 & 상대경로 준수 | 6 PNGs, abs_path_violations=0
------------------------------------------------------------------------------------
OVERALL VERDICT: ALL CHECKS PASSED
====================================================================================
```

---

## 6. 평가자 라이브 시연 — 문서 1건 처리 과정 X-Ray 추적 (`scripts/demo_trace.py`)

특정 문서를 입력했을 때 **① 원문 → ② 전처리/토큰화(제거 불용어·OOV 포함) → ③ NumPy TF-IDF(`TF × Smooth IDF → L2`) → ④ 분류 모델 확률 및 단어별 판단 기여도(`TF-IDF × 모델 가중치 w`) → ⑤ 코사인 유사도 Top-3 검색**까지 전체 의사결정 과정을 투명하게 추적하는 시연 스크립트입니다.

### 시연 실행 명령어
```bash
# 1. 기본 시연: 테스트셋 정분류 성공 1건(doc_id=3392) + BoW 한계 오분류 1건(doc_id=272) 자동 비교
python scripts/demo_trace.py

# 2. 특정 테스트 문서 지정 시연 (예: doc_id=1786 의학 ROC 곡선 글)
python scripts/demo_trace.py --doc-id 1786

# 3. 평가자 즉석 입력 문장 라이브 판정 시연
python scripts/demo_trace.py --text "NASA launched a new rocket into Mars orbit yesterday"
```

### 실제 시연 출력 예시 (정분류 vs BoW 한계 오분류)
```text
>>> [시연 1/2] 정상 분류 성공 사례 (doc_id=3392 | 실제 정답: sci.med)
[STEP 2] 정제 후 4335개 → 불용어/단글자 1631개 제거 → 사전 등록 1957개 / OOV 337개
[STEP 3] 상위 TF-IDF: malaria(L2=0.3583), hiv(0.3070), health(0.2293), vaccine(0.2213)
[STEP 4] 분류 확률: sci.med 92.8% ◀ 최종 예측 [✅ 정답 일치!]
  • 판단 근거 Top-3 (x·w): health(+0.4427), medical(+0.2449), disease(+0.2078)
[STEP 5] 코사인 유사도 Top-3: doc_id=724(sci.med, 0.5366), 3027(sci.med, 0.4818), 2073(sci.med, 0.4374)

>>> [시연 2/2] BoW 한계 오분류 사례 (doc_id=272 | 실제 정답: sci.med)
[STEP 1] "Think we can lose the sci.image.processing group from this thread, folks? Thanks bunches. spl"
[STEP 2] 불용어 6개(['think','we','can','the','from','this']) 제거 → 사전 등록 8개 / OOV 2개(['bunches','spl'])
[STEP 4] 분류 확률: comp.graphics 50.6% ◀ 최종 예측 (vs sci.med 24.9%) [❌ 오분류 (BoW 한계 사례!)]
  • 판단 근거 Top-3 (x·w): image(+0.7624), thanks(+0.3260), group(+0.2109)  ← 'lose' 기여도 +0.0005 (부정 문맥 상실)
```
