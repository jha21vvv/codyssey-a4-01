"""NumPy cosine-similarity document search engine."""

# [1차]: 반환 리스트, 시퀀스, 튜플 타입 힌트를 임포트합니다.
# [2차]: 검색 결과의 모양새((점수, 문서번호, 요약문))를 미리 약속해 두는 표지판입니다.
from typing import List, Sequence, Tuple

# [1차]: 벡터 내적(@) 및 L2 노름 계산을 순수 NumPy로 수행하기 위해 임포트합니다.
# [2차]: 수천 개 문서와 검색어의 각도를 한 번에 계산하는 수학 엔진입니다.
import numpy as np

# [1차]: 쿼리 전처리와 TF-IDF 벡터화를 위해 내부 모듈을 임포트합니다.
# [2차]: 사용자가 입력한 검색어도 문서와 똑같은 방식으로 세탁하고 숫자로 바꿀 도구를 가져옵니다.
from src.preprocessor import TextPreprocessor
from src.tfidf import NumpyTfidfVectorizer


def compute_cosine_similarity(
    doc_matrix: np.ndarray,
    query_vector: np.ndarray,
) -> np.ndarray:
    """Compute cosine similarity between every document vector and a query vector using NumPy."""
    # [1차]: 문서 행렬이 2차원(N x V)인지 검증합니다.
    # [2차]: 문서 표가 가로·세로가 있는 정상적인 2차원 표인지 먼저 확인합니다.
    if doc_matrix.ndim != 2:
        raise ValueError("doc_matrix must be a 2D NumPy array.")
    # [1차]: 쿼리 벡터를 1차원 float64 배열로 평탄화(ravel)하고 어휘 차원 일치를 검증합니다.
    # [2차]: 검색어 화살표를 한 줄로 펴고, 문서 표의 단어 칸 수와 개수가 맞는지 대조합니다.
    q_vec = np.asarray(query_vector, dtype=np.float64).ravel()
    if doc_matrix.shape[1] != q_vec.shape[0]:
        raise ValueError("Feature dimension mismatch between doc_matrix and query_vector.")

    # [1차]: 쿼리 벡터의 L2 노름(길이)이 0이면(OOV 등) 모든 문서 유사도를 0.0으로 반환합니다.
    # [2차]: 사전에 아는 단어가 하나도 없는 검색어라면 계산기 오류 없이 전원 0점을 돌려줍니다.
    q_norm = float(np.linalg.norm(q_vec))
    if q_norm == 0.0:
        return np.zeros(doc_matrix.shape[0], dtype=np.float64)

    # [1차]: 각 문서 행의 L2 노름을 구하고, 0인 문서 행은 1.0으로 치환해 0 나눗셈을 방어합니다.
    # [2차]: 혹시 내용이 비어 길이가 0인 문서가 섞여 있어도 나눗셈 오류가 안 나도록 쿠션을 깝니다.
    doc_norms = np.linalg.norm(doc_matrix, axis=1)
    safe_doc_norms = np.where(doc_norms > 0.0, doc_norms, 1.0)
    # [1차]: 행렬-벡터 곱(@)으로 모든 문서와 쿼리의 내적을 한 번에 계산합니다.
    # [2차]: 3,799개 문서와 검색어의 겹치는 정도를 단 한 줄의 곱셈으로 동시에 계산합니다.
    dots = doc_matrix @ q_vec
    # [1차]: 내적을 (문서 길이 × 쿼리 길이)로 나누어 코사인 유사도를 구하고 [0.0, 1.0] 범위로 클리핑합니다.
    # [2차]: 부동소수점 미세 오차로 1.0000001이 나오지 않게 깔끔하게 0~1 사이 점수로 다듬습니다.
    scores = np.where(doc_norms > 0.0, dots / (safe_doc_norms * q_norm), 0.0)
    return np.clip(scores, 0.0, 1.0)


def make_snippet(text: str, max_chars: int = 160) -> str:
    """Collapse whitespace and truncate document text to a single-line snippet."""
    # [1차]: 줄바꿈과 여러 공백을 단일 공백으로 합쳐 한 줄 문자열로 정리합니다.
    # [2차]: 여러 줄로 퍼진 긴 글을 검색 결과창에 보기 좋게 한 줄로 납작하게 폅니다.
    compact = " ".join(text.split())
    # [1차]: 최대 길이 이하면 그대로 반환하고, 초과하면 끝을 자르고 '...'을 붙입니다.
    # [2차]: 160자가 넘어가면 뒷부분을 깔끔하게 줄임표(...)로 마감합니다.
    if len(compact) <= max_chars:
        return compact
    return compact[: max_chars - 3].rstrip() + "..."


class CosineSearchEngine:
    """TF-IDF + NumPy cosine similarity search engine with deterministic tie-breaking."""

    def __init__(
        self,
        preprocessor: TextPreprocessor,
        vectorizer: NumpyTfidfVectorizer,
        doc_matrix: np.ndarray,
        doc_ids: Sequence[int],
        texts: Sequence[str],
        snippet_chars: int = 160,
    ) -> None:
        # [1차]: 검색에 필요한 전처리기, TF-IDF 모델, 문서 행렬, 문서 ID·원문을 보관합니다.
        # [2차]: 검색창 뒤편에 세탁기, 단어장, 도서관 색인표, 원본 책들을 모두 세팅해 둡니다.
        self.preprocessor = preprocessor
        self.vectorizer = vectorizer
        self.doc_matrix = doc_matrix
        self.doc_ids = list(doc_ids)
        self.texts = list(texts)
        self.snippet_chars = snippet_chars

    def search(self, query: str, top_k: int = 5) -> List[Tuple[float, int, str]]:
        """Return top-K most similar documents as (score, doc_id, text_snippet)."""
        # [1차]: top_k가 0 이하이거나, 문서가 없거나, 빈 쿼리이면 즉시 빈 리스트를 반환합니다.
        # [2차]: 검색어를 안 치거나 0개를 보여달라고 하면 괜히 계산하지 않고 빈 결과를 돌려줍니다.
        if top_k <= 0 or not self.texts:
            return []
        if not query or not isinstance(query, str) or not query.strip():
            return []

        # [1차]: 쿼리를 문서와 동일한 전처리기로 토큰화하고, 남은 토큰이 없으면 빈 리스트를 반환합니다.
        # [2차]: 'the and is'처럼 불용어만 입력한 경우 알맹이 단어가 없으니 빈 결과를 돌려줍니다.
        query_tokens = self.preprocessor.tokenize(query)
        if not query_tokens:
            return []

        # [1차]: 학습된 TF-IDF 벡터라이저로 쿼리를 1차원 벡터로 변환하고 전 문서와 코사인 유사도를 구합니다.
        # [2차]: 검색어를 숫자 화살표로 바꾼 뒤 3,799개 문서 화살표와 일제히 각도를 재어 점수를 매깁니다.
        query_vec = self.vectorizer.transform([query_tokens])[0]
        scores = compute_cosine_similarity(self.doc_matrix, query_vec)

        # [1차]: 점수 내림차순(-score), 동률 시 doc_id 오름차순으로 결정론적 정렬을 수행합니다.
        # [2차]: 점수가 높은 문서부터 줄을 세우되, 완전 동점이면 번호가 빠른 문서를 먼저 보여줍니다.
        ranked_indices = sorted(
            range(len(self.doc_ids)),
            key=lambda i: (-float(scores[i]), self.doc_ids[i]),
        )

        # [1차]: 요청한 top_k가 전체 문서 수를 넘지 않도록 클램핑한 뒤 상위 k개 튜플을 구성합니다.
        # [2차]: 문서가 4개뿐인데 100개를 달라고 해도 에러 없이 있는 4개만 예쁘게 포장합니다.
        k = min(top_k, len(ranked_indices))
        results: List[Tuple[float, int, str]] = []
        for idx in ranked_indices[:k]:
            score = round(float(scores[idx]), 6)
            doc_id = int(self.doc_ids[idx])
            snippet = make_snippet(self.texts[idx], max_chars=self.snippet_chars)
            results.append((score, doc_id, snippet))

        return results
