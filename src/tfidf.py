"""Pure-NumPy TF-IDF implementation and Scikit-learn verification utilities."""

# [1차]: 토큰의 문서 빈도(DF)와 전체 출현 빈도(TF)를 빠르게 집계하기 위해 Counter를 임포트합니다.
# [2차]: 단어별로 몇 번 나왔는지 바를 정(正)자로 빠르게 세어주는 자동 계수기입니다.
from collections import Counter
# [1차]: 반환 딕셔너리와 시퀀스·유니온 타입 힌트를 임포트합니다.
# [2차]: 함수가 어떤 형태의 값을 받고 돌려주는지 명시하는 설계도 주석 도구입니다.
from typing import Any, Dict, List, Optional, Sequence, Union

# [1차]: TF-IDF 행렬 연산(로그, 원소곱, L2 노름)을 순수 NumPy로 수행하기 위해 임포트합니다.
# [2차]: 수천×수천 숫자 표를 눈 깜짝할 사이에 곱하고 나누는 초고속 행렬 계산기입니다.
import numpy as np
# [1차]: 오직 검증(verify_against_sklearn) 용도로만 Scikit-learn TfidfVectorizer를 임포트합니다.
# [2차]: 내 손으로 만든 계산기가 정확한지 대조해볼 공식 정답지 채점기입니다.
from sklearn.feature_extraction.text import TfidfVectorizer


class NumpyTfidfVectorizer:
    """TF-IDF vectorizer implemented using only NumPy for core matrix math."""

    def __init__(
        self,
        min_df: Union[int, float] = 1,
        max_df: Union[int, float] = 1.0,
        max_features: Optional[int] = None,
        sublinear_tf: bool = False,
        smooth_idf: bool = True,
        norm: Optional[str] = "l2",
    ) -> None:
        # [1차]: 지원하는 정규화 방식('l2' 또는 None) 외의 잘못된 인자를 사전 차단합니다.
        # [2차]: 메뉴판에 없는 정규화 옵션을 주문하면 바로 안내 메시지를 띄워 실수를 막습니다.
        if norm not in ("l2", None):
            raise ValueError(f"Unsupported norm: {norm}. Expected 'l2' or None.")
        # [1차]: 하이퍼파라미터를 인스턴스 속성에 저장합니다.
        # [2차]: 단어 필터링 기준과 수식 옵션을 계산기 메모리에 기억해 둡니다.
        self.min_df = min_df
        self.max_df = max_df
        self.max_features = max_features
        self.sublinear_tf = sublinear_tf
        self.smooth_idf = smooth_idf
        self.norm = norm

        # [1차]: fit() 이후 채워질 어휘 사전({단어: 열 인덱스}), 어휘 리스트, IDF 벡터, 문서 수입니다.
        # [2차]: 아직 책을 읽기 전이라 비어 있는 도서관 색인 카드함과 가중치 표입니다.
        self.vocabulary_: Dict[str, int] = {}
        self.feature_names_: List[str] = []
        self.idf_: Optional[np.ndarray] = None
        self.n_docs_: int = 0

    def _resolve_df_bounds(self, n_docs: int) -> tuple[int, int]:
        # [1차]: min_df가 실수(비율)면 올림(ceil)하여 문서 수로, 정수면 그대로 하한으로 변환합니다.
        # [2차]: "전체 책의 1% 이상"처럼 비율로 적힌 기준을 실제 권수(정수)로 환산합니다.
        min_count = (
            int(np.ceil(self.min_df * n_docs))
            if isinstance(self.min_df, float)
            else int(self.min_df)
        )
        # [1차]: max_df가 실수(비율)면 내림(floor)하여 문서 수로, 정수면 그대로 상한으로 변환합니다.
        # [2차]: "전체 책의 85% 이하" 기준을 실제 최대 허용 권수로 환산합니다.
        max_count = (
            int(np.floor(self.max_df * n_docs))
            if isinstance(self.max_df, float)
            else int(self.max_df)
        )
        return min_count, max_count

    def fit(self, tokenized_docs: Sequence[Sequence[str]]) -> "NumpyTfidfVectorizer":
        """Build vocabulary and compute IDF weights from tokenized training documents."""
        # [1차]: 입력 말뭉치의 문서 개수를 확인하고, 빈 말뭉치면 예외를 발생시킵니다.
        # [2차]: 책이 한 권도 없는 빈 도서관에서는 색인을 만들 수 없으니 즉시 경고를 냅니다.
        n_docs = len(tokenized_docs)
        if n_docs == 0:
            raise ValueError("Cannot fit TF-IDF on an empty corpus.")
        self.n_docs_ = n_docs

        # [1차]: 각 단어가 몇 개의 문서에 등장했는지(DF)와 전체 출현 횟수(total_tf)를 집계합니다.
        # [2차]: "몇 권의 책에 나왔는지(DF)"와 "총 몇 번 나왔는지(TF)"를 기록할 두 개의 장부입니다.
        doc_freq: Counter[str] = Counter()
        total_tf: Counter[str] = Counter()

        # [1차]: 각 문서의 토큰 리스트를 순회하며 DF와 총 TF를 누적합니다.
        # [2차]: 책을 한 권씩 넘기며 어떤 단어가 들어있는지 장부에 적습니다.
        for tokens in tokenized_docs:
            if not tokens:
                continue
            # [1차]: set(tokens)로 중복을 제거하여 한 문서에서 같은 단어가 여러 번 나와도 DF는 1만 증가시킵니다.
            # [2차]: 한 책에 'rocket'이 10번 나와도 "이 책에 나왔다"고 딱 1권으로만 셉니다.
            unique_tokens = set(tokens)
            for tok in unique_tokens:
                doc_freq[tok] += 1
            # [1차]: 전체 말뭉치 기준 출현 횟수는 중복을 포함해 모두 더합니다.
            # [2차]: 총 몇 번 쓰였는지 세는 장부에는 10번 나온 것을 그대로 10으로 더합니다.
            total_tf.update(tokens)

        # [1차]: min_df ~ max_df 범위 안에 들어오는 유효 단어만 필터링합니다.
        # [2차]: 너무 드문 오타와 너무 흔한 단어를 쳐내고 알짜 단어만 후보로 남깁니다.
        min_count, max_count = self._resolve_df_bounds(n_docs)
        kept_terms = [
            term
            for term, df in doc_freq.items()
            if min_count <= df <= max_count
        ]

        # [1차]: max_features 상한이 지정된 경우 총 출현 빈도 내림차순·알파벳 오름차순으로 상위 단어만 자릅니다.
        # [2차]: 단어장 칸 수가 정해져 있다면 가장 자주 쓰인 인기 단어부터 우선 선발합니다.
        if self.max_features is not None and len(kept_terms) > self.max_features:
            kept_terms.sort(key=lambda t: (-total_tf[t], t))
            kept_terms = kept_terms[: self.max_features]

        # [1차]: Scikit-learn과 동일하게 최종 어휘 사전을 알파벳 오름차순으로 정렬합니다.
        # [2차]: 색인 카드가 찾기 쉽도록 단어들을 A부터 Z까지 가나다순으로 가지런히 배열합니다.
        kept_terms.sort()
        if not kept_terms:
            raise ValueError(
                "Vocabulary is empty after applying min_df/max_df/max_features."
            )

        # [1차]: 정렬된 어휘 리스트와 {단어: 열 번호} 매핑 딕셔너리를 저장합니다.
        # [2차]: 각 단어에 0번부터 8,045번까지 고유한 열(Column) 좌석 번호를 배정합니다.
        self.feature_names_ = kept_terms
        self.vocabulary_ = {term: idx for idx, term in enumerate(kept_terms)}

        # [1차]: 어휘 순서에 맞춘 문서 빈도(df) NumPy float64 배열을 생성합니다.
        # [2차]: 단어별 등장 책 수(df)를 고속 계산용 NumPy 숫자 줄로 옮겨 담습니다.
        df_array = np.array(
            [doc_freq[term] for term in kept_terms], dtype=np.float64
        )
        # [1차]: smooth_idf=True면 ln((1+N)/(1+df))+1, False면 ln(N/df)+1 공식을 벡터 연산으로 계산합니다.
        # [2차]: 흔한 단어는 점수를 깎고 드문 핵심 단어는 점수를 높여주는 희소성 가중치(IDF)를 구합니다.
        if self.smooth_idf:
            self.idf_ = np.log((1.0 + n_docs) / (1.0 + df_array)) + 1.0
        else:
            self.idf_ = np.log(n_docs / df_array) + 1.0

        return self

    def transform(self, tokenized_docs: Sequence[Sequence[str]]) -> np.ndarray:
        """Transform tokenized documents into a NumPy TF-IDF matrix."""
        # [1차]: fit()을 호출하지 않고 transform()을 먼저 부르면 RuntimeError를 발생시킵니다.
        # [2차]: 단어 사전도 안 만들어두고 문서를 숫자로 바꾸려 하면 순서를 지키라고 알려줍니다.
        if self.idf_ is None or not self.vocabulary_:
            raise RuntimeError("Vectorizer must be fitted before calling transform().")

        # [1차]: (문서 수 × 어휘 수) 크기의 0으로 초기화된 2차원 NumPy TF 행렬을 할당합니다.
        # [2차]: 세로는 문서, 가로는 단어인 거대한 빈 엑셀 표(초기값 0)를 펼칩니다.
        n_docs = len(tokenized_docs)
        n_vocab = len(self.vocabulary_)
        tf_matrix = np.zeros((n_docs, n_vocab), dtype=np.float64)

        # [1차]: 각 문서의 토큰이 어휘 사전에 존재하면 해당 (행, 열) 셀의 빈도를 1씩 증가시킵니다.
        # [2차]: 문서를 읽으며 사전에 있는 단어가 나올 때마다 엑셀 표의 해당 칸에 1씩 더합니다.
        vocab = self.vocabulary_
        for row_idx, tokens in enumerate(tokenized_docs):
            for tok in tokens:
                col_idx = vocab.get(tok)
                if col_idx is not None:
                    tf_matrix[row_idx, col_idx] += 1.0

        # [1차]: sublinear_tf=True면 0보다 큰 TF 값에만 1 + ln(tf) 로그 스케일링을 적용합니다.
        # [2차]: 한 단어가 100번 도배되어도 점수가 100배로 폭주하지 않게 로그로 부드럽게 눌러줍니다.
        if self.sublinear_tf:
            nonzero_mask = tf_matrix > 0.0
            tf_matrix[nonzero_mask] = 1.0 + np.log(tf_matrix[nonzero_mask])

        # [1차]: NumPy 브로드캐스팅으로 모든 행(문서)에 1차원 IDF 벡터를 원소별 곱셈합니다.
        # [2차]: 빈도 표(TF)의 모든 칸에 각 단어의 희소성 가중치(IDF)를 한꺼번에 곱합니다.
        tfidf_matrix = tf_matrix * self.idf_

        # [1차]: norm='l2'일 때 각 행의 L2 노름을 계산해 나누되, 영벡터는 1.0으로 치환해 NaN을 방지합니다.
        # [2차]: 모든 문서 화살표의 길이를 1.0으로 맞추되, 빈 문서(길이 0)에서 0 나누기 오류가 나지 않게 방어합니다.
        if self.norm == "l2":
            row_norms = np.linalg.norm(tfidf_matrix, axis=1, keepdims=True)
            safe_norms = np.where(row_norms > 0.0, row_norms, 1.0)
            tfidf_matrix = tfidf_matrix / safe_norms

        return tfidf_matrix

    def fit_transform(self, tokenized_docs: Sequence[Sequence[str]]) -> np.ndarray:
        """Fit vocabulary/IDF and transform the corpus in one call."""
        # [1차]: fit()과 transform()을 연쇄 호출해 학습과 행렬 변환을 한 번에 수행합니다.
        # [2차]: 단어 사전을 만드는 동시에 그 사전으로 바로 숫자 표까지 뽑아주는 원스톱 버튼입니다.
        return self.fit(tokenized_docs).transform(tokenized_docs)


def _identity_analyzer(tokens: Sequence[str]) -> Sequence[str]:
    """Pass pre-tokenized document lists directly into Scikit-learn."""
    # [1차]: 이미 토큰화가 끝난 리스트를 Scikit-learn이 다시 쪼개지 않고 그대로 쓰게 넘겨줍니다.
    # [2차]: "이미 단어 자르기는 끝났으니 그대로 점수만 계산해!"라고 넘겨주는 직통 통로입니다.
    return tokens


def verify_against_sklearn(
    tokenized_docs: Sequence[Sequence[str]],
    vectorizer: NumpyTfidfVectorizer,
    tolerance: float = 1e-6,
) -> Dict[str, Any]:
    """Compare custom NumPy TF-IDF matrix against Scikit-learn TfidfVectorizer."""
    # [1차]: 직접 구현한 NumPy 벡터라이저로 TF-IDF 행렬을 계산합니다.
    # [2차]: 먼저 우리가 직접 만든 NumPy 계산기로 답안지를 작성합니다.
    custom_matrix = vectorizer.fit_transform(tokenized_docs)

    # [1차]: 검증 재현성 기록을 위해 Scikit-learn에 넘길 동일 파라미터를 딕셔너리로 정리합니다.
    # [2차]: 채점할 때 어떤 규칙으로 비교했는지 리포트에 남길 설정 명세서를 적습니다.
    sklearn_params: Dict[str, Any] = {
        "analyzer": "identity (pre-tokenized)",
        "lowercase": False,
        "norm": vectorizer.norm,
        "use_idf": True,
        "smooth_idf": vectorizer.smooth_idf,
        "sublinear_tf": vectorizer.sublinear_tf,
        "min_df": vectorizer.min_df,
        "max_df": vectorizer.max_df,
        "max_features": vectorizer.max_features,
    }

    # [1차]: 동일한 설정의 Scikit-learn TfidfVectorizer를 생성하고 dense 배열로 변환합니다.
    # [2차]: 공식 정답지(Scikit-learn)도 똑같은 조건으로 돌려 비교용 표를 뽑습니다.
    sk_vectorizer = TfidfVectorizer(
        analyzer=_identity_analyzer,
        lowercase=False,
        preprocessor=None,
        tokenizer=None,
        token_pattern=None,
        norm=vectorizer.norm,
        use_idf=True,
        smooth_idf=vectorizer.smooth_idf,
        sublinear_tf=vectorizer.sublinear_tf,
        min_df=vectorizer.min_df,
        max_df=vectorizer.max_df,
        max_features=vectorizer.max_features,
    )
    sk_matrix = sk_vectorizer.fit_transform(tokenized_docs).toarray()

    # [1차]: 어휘 사전({단어: 인덱스})과 행렬 크기가 완전히 일치하는지 검사합니다.
    # [2차]: 단어장 번호표와 표의 가로·세로 크기가 정답지와 똑같은지 확인합니다.
    vocab_match = vectorizer.vocabulary_ == sk_vectorizer.vocabulary_
    shape_match = custom_matrix.shape == sk_matrix.shape

    # [1차]: 크기와 어휘가 일치하면 모든 셀의 절대 오차 최댓값과 평균값을 계산합니다.
    # [2차]: 수천만 개 칸을 하나도 빠짐없이 대조해 가장 큰 숫자 차이가 얼마인지 잽니다.
    if shape_match and vocab_match:
        abs_diff = np.abs(custom_matrix - sk_matrix)
        max_abs_diff = float(np.max(abs_diff))
        mean_abs_diff = float(np.mean(abs_diff))
    else:
        max_abs_diff = float("inf")
        mean_abs_diff = float("inf")

    # [1차]: 허용 오차(1e-6) 통과 여부와 상세 검증 로그를 딕셔너리로 반환합니다.
    # [2차]: "오차 6.66e-16으로 완벽 합격!" 같은 채점 성적표를 만들어 돌려줍니다.
    return {
        "passed": bool(vocab_match and shape_match and max_abs_diff < tolerance),
        "tolerance": tolerance,
        "max_abs_diff": max_abs_diff,
        "mean_abs_diff": mean_abs_diff,
        "vocab_match": vocab_match,
        "shape_match": shape_match,
        "matrix_shape": list(custom_matrix.shape),
        "sklearn_params": sklearn_params,
    }
