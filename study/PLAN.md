# PLAN.md — TF-IDF 기반 문서 검색 및 분류 시스템 구현 계획서

## 1. 프로젝트 개요 및 목표
* **프로젝트명**: NumPy 기반 TF-IDF 문서 검색 및 분류 시스템 (`codyssey-a4-01`)
* **핵심 목표**: 텍스트 전처리 → NumPy 순수 TF-IDF 벡터화 → Scikit-learn 오차 검증(`1e-6` 이내) → NumPy 코사인 유사도 문서 검색 → 다중 클래스 문서 분류 및 BoW 한계 분석까지 전체 NLP 파이프라인을 직접 구현하고 검증한다.
* **사용 데이터셋**: Scikit-learn 내장 `20 Newsgroups` 중 4개 카테고리 (`comp.graphics`, `rec.sport.baseball`, `sci.med`, `sci.space`)
  * `remove=('headers', 'footers', 'quotes')` 적용하여 이메일 헤더/서명/인용구로 인한 데이터 누수(Shortcut Learning)를 방지한다.
  * 결측치 및 20자 미만 빈 문서를 제거한 후에도 약 3,600건 이상의 문서를 확보하여 과제 조건(최소 500건, 2개 이상 카테고리)을 여유롭게 충족한다.
* **개발 환경 및 제약 사항**:
  * Python 3.10+ (`requirements.txt` 제공)
  * TF-IDF 핵심 행렬 계산 및 코사인 유사도 연산은 **순수 NumPy**만 사용
  * Scikit-learn은 `TfidfVectorizer` 검증 및 분류 모델(`LogisticRegression` / `LinearSVC`) 학습·평가 용도로만 사용

---

## 2. 모듈 설계 (Single Responsibility Principle)

| 모듈 경로 | 책임 및 주요 클래스/함수 | 비고 |
| :--- | :--- | :--- |
| `src/config.py` | 프로젝트 전역 상수 및 하이퍼파라미터 관리 (`PipelineConfig`) | 시드(`42`), 카테고리, `min_df`, `max_df`, `max_features` 중앙 관리 |
| `src/data_loader.py` | 20 Newsgroups 로드, 결측치/짧은 문서 필터링, `DatasetBundle` 반환, Stratified 8:2 Train/Test 분할 | 개인정보/헤더 제거, 재현성 확보 |
| `src/preprocessor.py` | 텍스트 정제(소문자화, URL/이메일/특수문자 제거), 정규식 기반 영어 토큰화, 불용어(Stopwords) 제거 | 오프라인 100% 재현 가능한 자체 불용어 사전 + 전처리 근거 문서화 |
| `src/tfidf.py` | `NumpyTfidfVectorizer` (fit / transform / fit_transform) 및 `verify_against_sklearn()` | `sublinear_tf`, `smooth_idf`, `norm='l2'` 지원, 오차 `< 1e-6` 검증 |
| `src/search_engine.py` | `CosineSearchEngine` — 쿼리 벡터화, NumPy 코사인 유사도 계산, 동률 시 문서 ID 오름차순 안정 정렬, Top-K 반환 | `(score, doc_id, text_snippet)` 튜플 리스트 반환 |
| `src/classifier.py` | `DocumentClassifier` — Logistic Regression / Linear SVM 학습, Accuracy/F1/Confusion Matrix 계산, 오분류 문서 추출 | Data leakage 방지를 위해 Train 전용 `fit` 적용 |
| `main.py` | CLI 진입점(`--query`, `--topk`, `--run-all`) 및 모듈 레벨 `search(query, top_k=5)` 함수 제공 | 과제 안 A(CLI) 및 안 B(함수 시그니처) 동시 충족 |

---

## 3. 예외 처리 및 엣지 케이스 설계 규격
1. **빈 문자열 / 공백 / 불용어만 포함된 쿼리**: 모든 토큰이 제거되어 영벡터(Zero Vector)가 되더라도 `ZeroDivisionError`나 `NaN` 없이 유사도 `0.0`으로 안전하게 처리한다.
2. **OOV(Out-of-Vocabulary) 쿼리**: 학습 어휘 사전에 없는 단어만 입력되어도 예외 없이 빈 결과 또는 유사도 `0.0`을 반환한다.
3. **동률 유사도 타이 브레이킹(Tie-breaking)**: 동일 점수 문서가 여러 개일 때 `(-score, doc_id)` 기준으로 결정론적 정렬을 수행한다.
4. **`top_k` 경계값 방어**: `top_k <= 0`이면 빈 리스트를 반환하고, `top_k > 문서 수`이면 전체 문서 수로 클램핑한다.
5. **Windows 콘솔 UTF-8 인코딩 방어**: `sys.stdout.reconfigure(encoding='utf-8')` 적용으로 한글 출력 깨짐을 방지한다.
6. **Data Leakage 방지**: 분류 실험 시 `TfidfVectorizer`는 반드시 `X_train`에만 `fit`하고 `X_test`에는 `transform`만 수행한다.

---

## 4. 인터페이스 규격

### (안 A) CLI 인터페이스
```bash
python main.py --query "NASA space shuttle launch orbit" --topk 5
python main.py --run-all
```

### (안 B) Python 함수 인터페이스
```python
from main import search
results = search("NASA space shuttle launch orbit", top_k=5)
# 반환형: List[Tuple[float, int, str]] -> [(score, doc_id, text_snippet), ...]
```

---

## 5. 단계별 마일스톤 (9단계 워크플로우)
1. **Step 1 (PLAN)**: 요구사항 분해 및 `PLAN.md`, `requirements.txt` 작성
2. **Step 2 (BUILD)**: `src/` 6개 모듈 및 `main.py` 점진적 구현
3. **Step 3 (TEST)**: `tests/test_pipeline.py` 초고속 단위 테스트(Mock/Synthetic 기반, 외부 네트워크 의존 없음, 100% 통과)
4. **Step 4 (AUDIT & DIAGRAMS)**: 실제 20 Newsgroups 실험 실행, `scripts/generate_diagrams_matplotlib.py`로 고해상도 PNG 다이어그램 생성(`diagrams/`), `스터디.md` 작성 (상대경로 임베딩 + 3개월 차 해설)
5. **Step 5 (REFINE & REPORT & VERIFIER)**: 엣지 케이스 점검, `REPORT.md`, `README.md`(필수 3단 구성 + 실행 방법 + 평가자 검증 공간), `scripts/verify_requirements.py` 작성
6. **Step 6 & 7 (2-TIER COMMENTS & NOTEBOOKLM)**: 전 프로덕션 소스 파일(`src/*.py`, `main.py`) 1차/2차 2단 주석 추가 → 테스트 재검증 → `scripts/build_notebooklm_source.py`로 `NOTEBOOKLM_FULL_SOURCE.txt` 생성 및 `NOTEBOOKLM_GUIDE.md` 작성
7. **Step 8 (CORE CODE STUDY)**: `study/핵심_코드_스터디.md` 작성 (핵심 코드 8선, `[1차-단어분해]` + `[2차-예시/비유]`)
8. **Step 9 (JUNIOR COMPLETE GUIDE)**: `study/3개월차_주니어_완전정복_가이드.md` 작성 (전문용어 선정의, 차트 선해독, 단계별 수치 예시, 초보자 Q&A)
