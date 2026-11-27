# REPORT.md — 세부 엔지니어링 및 트러블슈팅 리포트

## 1. 아키텍처 의사결정 및 자료구조/알고리즘 분석

### 1-1. 모듈 분리(SRP) 설계
프로젝트를 `config` → `data_loader` → `preprocessor` → `tfidf` → `search_engine` → `classifier` → `main`의 7개 독립 모듈로 분리했습니다. 이를 통해:
* 전처리 로직을 바꾸지 않고도 TF-IDF 파라미터(`smooth_idf`, `sublinear_tf`, `norm`)만 독립적으로 실험할 수 있습니다.
* 검색 엔진과 분류기 모두 동일한 `NumpyTfidfVectorizer`를 재사용하면서도, 분류기는 `X_train` 전용 `fit()`을 강제하여 Data Leakage를 원천 차단합니다.

### 1-2. 시간·공간 복잡도 및 메모리 계산
* **어휘 구축 (`fit`)**: 전체 문서 수 $N=3{,}799$, 총 토큰 수 $T$에 대해 `Counter`와 문서별 `set(tokens)`를 사용하여 $O(T + V \log V)$ 시간에 완료됩니다.
* **TF-IDF 행렬 (`transform`)**: 행렬 크기 $N \times V = 3{,}799 \times 8{,}046$, `float64`(8 bytes) 기준 약 **244 MB** 메모리를 사용하여 일반 PC에서도 순수 NumPy dense 연산이 1초 내외로 실행됩니다.
* **코사인 유사도 검색 (`search`)**: 행렬-벡터 곱 `doc_matrix @ q_vec`는 BLAS 기반 $O(N \cdot V)$ 벡터화 연산으로 수 밀리초 내에 완료됩니다.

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
