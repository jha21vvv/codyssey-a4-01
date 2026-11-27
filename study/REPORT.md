# REPORT.md — 세부 엔지니어링 및 트러블슈팅 리포트

## 1. 아키텍처 의사결정 및 자료구조/알고리즘 분석

### 1-1. 모듈 분리(SRP) 설계
프로젝트를 `config` → `data_loader` → `preprocessor` → `tfidf` → `search_engine` → `classifier` → `main`의 7개 독립 모듈로 분리했습니다. 이를 통해:
* 전처리 로직을 바꾸지 않고도 TF-IDF 파라미터(`smooth_idf`, `sublinear_tf`, `norm`)만 독립적으로 실험할 수 있습니다.
* 검색 엔진과 분류기 모두 동일한 `NumpyTfidfVectorizer`를 재사용하면서도, 분류기는 `X_train` 전용 `fit()`을 강제하여 Data Leakage를 원천 차단합니다.

### 1-2. 시간·공간 복잡도 및 메모리 계산 (현행 3.8K vs 1M+ 병목 진단)
* **어휘 구축 (`fit`)**: 전체 문서 수 $N=3{,}799$, 총 토큰 수 $T$에 대해 `Counter`와 문서별 `set(tokens)`를 사용하여 $O(T + V \log V)$ 시간에 완료됩니다.
* **TF-IDF 행렬 (`transform`)**: 행렬 크기 $N \times V = 3{,}799 \times 8{,}046$, `float64`(8 bytes) 기준 약 **244 MB** 메모리를 사용하여 일반 PC에서도 순수 NumPy dense 연산이 1초 내외로 실행됩니다.
* **코사인 유사도 검색 (`search`)**: 행렬-벡터 곱 `doc_matrix @ q_vec`는 BLAS 기반 $O(N \cdot V)$ 벡터화 연산으로 수 밀리초 내에 완료됩니다.
* **1M(100만 건) 스케일 시 Dense 병목 정량화**:
  * 문서가 $N = 1{,}000{,}000$건으로 늘고 어휘가 $V = 100{,}000$개로 확장되면, 현행 `float64` Dense 행렬은 $10^6 \times 10^5 \times 8\text{ B} = \mathbf{800\text{ GB}}$(현재 $V=8{,}046$ 고정 시에도 **64.4 GB**)가 필요하여 단일 노드에서 즉시 OOM이 발생합니다.
  * 단일 쿼리 내적 연산량도 $2 \times 10^{11}$ FLOPs로 폭증해, 메모리 대역폭 50 GB/s 환경에서 **쿼리당 ~16초(16,000 ms)** 이상 지연됩니다. 이를 해결하기 위한 1M+ 스케일 아키텍처 설계를 **섹션 4**에 정리했습니다.

---

## 2. 초고속 단위 테스트 자동화 벤치마크 (`tests/test_pipeline.py`)

| 항목 | 결과 |
| :--- | :--- |
| 테스트 프레임워크 | Python 표준 `unittest` + `unittest.mock` |
| 총 테스트 케이스 | **18건** (데이터 로더 3, 전처리기 3, TF-IDF 6, 검색 엔진 4, 분류기·CLI 2) |
| 통과율 | **100% (18 / 18 PASS)** |
| 실행 시간 | **0.181초** (외부 네트워크 다운로드 0회, 완전 오프라인 Mock 검증) |

---

## 3. 발견된 엣지 케이스 및 트러블슈팅 해결 내역

### 3-1. `max_features` 경계에서의 Scikit-learn 불안정 정렬(Unstable Sort) 트러블슈팅
* **현상**: 초기 설정(`min_df=2, max_features=3000`)으로 3,799건의 실제 데이터를 검증했을 때, `shape_match=True`임에도 `vocab_match=False`가 발생했습니다.
* **원인 분석**: Scikit-learn `CountVectorizer._limit_features()` 내부 코드를 확인한 결과 `(-tfs[mask]).argsort()[:limit]`를 사용하는데, NumPy 기본 `argsort`(quicksort)는 **불안정 정렬**이므로 3,000번째 순위 경계에 동일 총 빈도(`tf`)를 가진 단어들이 여럿 걸릴 때 입력 순서에 따라 임의의 단어가 선택됩니다.
* **해결**: `max_features=None`으로 두고 통계적으로 명확한 결정론적 기준인 `min_df=5, max_df=0.85`를 적용한 결과, 어휘 8,046개가 100% 일치하며 **최대 절대 오차 `6.661e-16`**(부동소수점 머신 엡실론 수준)을 달성했고 분류 정확도도 `91.58% → 94.08%`로 오히려 상승했습니다.

### 3-2. 동일 문서 내 중복 토큰의 문서 빈도(DF) 과대계산 방어
* **위험**: 한 문서 안에 `"rocket"`이 10번 등장할 때 단순 카운트하면 `df["rocket"]`이 10으로 증가해 IDF가 왜곡됩니다.
* **해결**: `fit()`에서 각 문서의 토큰 리스트를 `unique_tokens = set(tokens)`로 변환한 뒤 `doc_freq[tok] += 1`을 수행하고, 전용 단위 테스트(`test_duplicate_token_in_single_doc_does_not_inflate_df`)로 회귀를 방지했습니다.

### 3-3. 영벡터(Zero Vector) / OOV 쿼리 / 빈 쿼리 `NaN` 방어
* **위험**: 불용어만 입력하거나 어휘에 없는 단어(OOV)만 입력하면 벡터 노름이 `0.0`이 되어 `0 / 0 = NaN`이 발생합니다.
* **해결**: L2 정규화와 코사인 유사도 계산 모두 `safe_norms = np.where(norms > 0.0, norms, 1.0)` 및 `if q_norm == 0.0: return np.zeros(...)` 가드를 적용했습니다.

### 3-4. 코사인 유사도 동률 시 결정론적 타이 브레이킹(Tie-breaking)
* **해결**: `sorted(range(len(self.doc_ids)), key=lambda i: (-float(scores[i]), self.doc_ids[i]))`를 적용해 동일 점수 문서가 존재할 때 항상 `doc_id` 오름차순으로 일관된 순위를 반환합니다.

### 3-5. Windows 콘솔 UTF-8 한글 인코딩 및 마크다운 상대경로 강제화
* **UTF-8 방어**: `main.py`와 `scripts/verify_requirements.py` 진입 시 `sys.stdout.reconfigure(encoding="utf-8", errors="replace")`를 호출합니다.
* **상대경로 강제**: 모든 마크다운 문서의 이미지 링크를 `diagrams/*.png` 또는 `../diagrams/*.png` 상대경로로만 작성하고, `scripts/verify_requirements.py`의 `check_markdown_relative_image_paths()`가 `file:///` 또는 드라이브 절대경로 혼입을 자동 감시합니다.

---

## 4. 1M+ 대규모 스케일 대응 아키텍처 및 리소스·지연 추정

현행 과제 구현은 교육 및 NumPy 순수 구현 제약 준수를 위해 Dense 행렬(`3,799 × 8,046 ≈ 244 MB`)을 사용하지만, 실무 프로덕션의 **100만 건(1M) ~ 1,000만 건(10M) 이상** 코퍼스에서는 아래 5단계 아키텍처로 전환해야 합니다.

### 4-1. 희소 저장소 (Sparse Storage — CSR + `float32`)
* **설계**: 문서당 평균 고유 토큰 수 $\bar{k} \approx 80$ (희소도 **99.92%**, $V = 100{,}000$ 기준)일 때 0이 아닌 원소(NNZ)만 저장하는 **CSR(Compressed Sparse Row)** 포맷(`data: float32(4B)`, `indices: int32(4B)`, `indptr: int32(4B)`)을 사용합니다.
* **메모리 추정 (1M 문서)**:
  $$\text{RAM}_{\text{CSR}} \approx (10^6 \times 80) \times (4 + 4)\text{ B} + 10^6 \times 4\text{ B} \approx \mathbf{644\text{ MB}}$$
  → Dense(`800 GB`) 대비 약 **1,240배** 메모리를 절감하며, `float16` 양자화 적용 시 **~480 MB**까지 축소됩니다.

### 4-2. 역색인 (Inverted Index + Block-Max WAND)
* **설계**: `term → [(doc_id, tf_idf_weight), ...]` 구조의 **역색인(Inverted Index)**을 구축합니다. 쿼리 단어(평균 3~5개)에 해당하는 포스팅 리스트(Posting List)만 순회하므로 전체 문서 $N$을 스캔하지 않습니다.
* **조기 종료 최적화**: 포스팅 리스트를 블록 단위 최대 가중치와 함께 저장하는 **Block-Max WAND(BMW)** 알고리즘을 적용하면, 현재 Top-K 최하위 점수를 넘길 수 없는 문서를 건너뛰어 평가 문서 수를 90% 이상 줄입니다.
* **예상 리소스 및 지연 (1M 문서, 단일 노드 8 vCPU)**:
  * **인덱스 크기**: Delta/VarInt ID 압축 + `float16` 가중치 적용 시 **~350–500 MB** (디스크/페이지 캐시 상주)
  * **검색 지연 (Top-10)**: **p50 ~8 ms / p95 ~25 ms** (초당 처리량 약 **400–800 QPS**)

### 4-3. 근사 최근접 이웃 (ANN — HNSW / IVF-PQ, 하이브리드·의미 검색 확장)
* **설계**: BoW 한계를 보완하기 위해 Sentence-BERT 등 768차원 밀집 임베딩을 결합한 **Hybrid Search(역색인 TF-IDF/BM25 + Dense ANN)**로 확장 시, 전수 코사인 탐색 대신 **ANN(Approximate Nearest Neighbor)** 인덱스를 적용합니다.
* **인덱스 옵션별 추정 (1M × 768-dim `float32` 원본 = 3.07 GB)**:
  * **HNSW** (`M=16, efConstruction=200, efSearch=64`): RAM **~3.8–4.2 GB**, Recall@10 **≥ 97%**, 검색 지연 **p50 ~5 ms / p95 ~15 ms**
  * **IVF-PQ** (`nlist=4096, m=32, 8-bit`, 메모리 최적화): 벡터당 32B 압축 → RAM **~60–90 MB**(원본 대비 ~40배 압축), Recall@10 **~89–92%**, 검색 지연 **p50 ~4 ms / p95 ~12 ms** (필요 시 상위 100개만 원본 벡터로 Re-ranking하여 Recall 96%+ 복원)

### 4-4. 분산 샤딩 (Horizontal Sharding — Scatter-Gather & Global IDF)
* **설계**: 1M~10M+ 문서와 고트래픽(1,000+ QPS) 대응을 위해 문서를 `hash(doc_id) % S`로 **$S$개 샤드**에 수평 분할합니다 (예: 1M 기준 $S=4$ 샤드·샤드당 25만 건, 10M 기준 $S=16$ 샤드·샤드당 62.5만 건).
* **Scatter-Gather 흐름**: Coordinator가 모든 샤드에 쿼리를 병렬 fan-out → 각 샤드가 로컬 Top-K 반환(샤드당 **~5–10 ms**) → Coordinator가 Min-Heap으로 최종 Top-K 병합 (네트워크 RTT 2~5 ms 포함 **p95 ~25–45 ms**).
* **Global IDF 일관성 보장**: 샤드별 로컬 DF만 쓰면 희귀어 점수가 왜곡되므로, 중앙 메타스토어(Redis/ZooKeeper)에 주기적으로 집계된 **Global DF/IDF 테이블 스냅샷**을 각 샤드에 브로드캐스트하여 샤드 간 점수 스케일을 통일합니다.

### 4-5. 온라인 인크리멘탈 처리 & 배치/스트리밍 파이프라인
* **실시간 색인 (Streaming / Near-Real-Time)**:
  * 신규 문서는 **Kafka → 인덱서 워커**를 통해 메모리 버퍼(In-memory Inverted Index)에 즉시 반영(색인 가시화 지연 **< 1초**, 처리량 **~5,000 docs/sec/worker**)됩니다.
  * 버퍼가 임계치(예: 10,000건)에 도달하면 불변 세그먼트(Immutable Segment)로 디스크에 플러시하고, 백그라운드에서 **LSM-Tree 스타일 세그먼트 병합(Compaction)**을 수행합니다(Lucene/Elasticsearch 방식).
* **증분 IDF 및 온라인 분류 학습 (Batch + Online Hybrid)**:
  * 신규 문서 유입 시 전체 행렬을 재구축하지 않고 `doc_freq` 카운터만 $O(|d|)$로 증분 갱신하며, IDF 가중치는 **배치 주기(1시간~1일)**로 리밸런싱합니다(1M 규모에서 신규 1,000건 유입 시 IDF 변동률 < 0.1%).
  * 1M 문서 분류 모델 학습은 일괄 `LogisticRegression` 대신 **`HashingVectorizer(n_features=2^18)` + `SGDClassifier(loss='log_loss').partial_fit()`** 미니배치(배치 크기 2,048건) 스트리밍 파이프라인으로 전환하여, 고정 메모리 **< 500 MB**에서 1M 건 1-Epoch 학습을 **~15–30초** 내에 완료합니다.

### 4-6. 1M(100만 건) 문서 기준 아키텍처별 예상 리소스 · 지연 비교표 (추정)

| 아키텍처 단계 | 저장 포맷 / 인덱스 | 예상 메모리 (RAM) | 검색 지연 (p50 / p95) | 색인 / 학습 처리 | 적용 적합 규모 |
| :--- | :--- | :---: | :---: | :---: | :---: |
| **현행 (과제 구현)** | NumPy Dense `float64` ($V=100\text{K}$) | ~800 GB *(OOM)* | ~16,000 ms *(불가)* | 일괄 `fit_transform` | ≤ 10K 문서 (학습/검증용) |
| **1단계: 희소 행렬** | SciPy CSR `float32` ($\bar{k}=80$) | **~644 MB** | ~120 / 250 ms | 배치 CSR 변환 (~15s) | 10K ~ 500K 문서 |
| **2단계: 역색인** | Inverted Index + Block-Max WAND | **~450 MB** | **~8 / 25 ms** | NRT 세그먼트 (< 1s) | 500K ~ 5M 문서 (단일 노드) |
| **3단계: 하이브리드 ANN** | Inverted Index + HNSW / IVF-PQ | **~4.2 GB** *(HNSW)* / **~550 MB** *(IVF-PQ)* | **~12 / 30 ms** *(Fusion)* | 비동기 임베딩 워커 | 1M ~ 10M 의미+키워드 검색 |
| **4단계: 분산 샤딩** | 4~16 샤드 Scatter-Gather + Kafka | 샤드당 **~200–500 MB** | **~18 / 45 ms** *(RTT 포함)* | 스트리밍 + `SGDClassifier` | **1M ~ 100M+ 프로덕션** |

