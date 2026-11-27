"""Text cleaning, regex tokenization, and stopword removal pipeline."""

# [1차]: 정규표현식 기반 문자열 치환을 위해 표준 라이브러리 re를 임포트합니다.
# [2차]: 글 속에서 URL·이메일·특수기호만 쏙쏙 골라 지우는 정밀 핀셋을 꺼냅니다.
import re
# [1차]: 불변 집합(FrozenSet) 및 시퀀스 타입 힌트를 임포트합니다.
# [2차]: 단어 사전을 안전하게 읽기 전용으로 묶어두기 위한 타입 이름표입니다.
from typing import FrozenSet, Iterable, List, Optional, Sequence


# [1차]: 오프라인 100% 재현성을 위해 내장 정의한 영어 기능어 및 뉴스그룹 공통 불용어 집합입니다.
# [2차]: 'the', 'and', 'is'처럼 모든 글에 다 들어가서 주제 구분에 방해만 되는 껍데기 단어 목록입니다.
DEFAULT_ENGLISH_STOPWORDS: FrozenSet[str] = frozenset(
    {
        "a", "about", "above", "after", "again", "against", "all", "am", "an",
        "and", "any", "are", "aren", "as", "at", "be", "because", "been",
        "before", "being", "below", "between", "both", "but", "by", "can",
        "cannot", "could", "couldn", "did", "didn", "do", "does", "doesn",
        "doing", "don", "down", "during", "each", "few", "for", "from",
        "further", "had", "hadn", "has", "hasn", "have", "haven", "having",
        "he", "her", "here", "hers", "herself", "him", "himself", "his", "how",
        "if", "in", "into", "is", "isn", "it", "its", "itself", "just", "ll",
        "me", "might", "more", "most", "must", "my", "myself", "no", "nor",
        "not", "now", "of", "off", "on", "once", "only", "or", "other", "our",
        "ours", "ourselves", "out", "over", "own", "re", "same", "she",
        "should", "shouldn", "so", "some", "such", "than", "that", "the",
        "their", "theirs", "them", "themselves", "then", "there", "these",
        "they", "this", "those", "through", "to", "too", "under", "until",
        "up", "ve", "very", "was", "wasn", "we", "were", "weren", "what",
        "when", "where", "which", "while", "who", "whom", "why", "will",
        "with", "won", "would", "wouldn", "you", "your", "yours", "yourself",
        "yourselves", "also", "one", "two", "get", "got", "like", "know",
        "think", "well", "use", "used", "using", "even", "much", "many",
        "make", "made", "way", "see", "may", "said", "say", "still", "want",
        "really", "actually", "something", "anything", "someone", "anyone",
        "thing", "things", "lot", "etc", "edu", "com", "org", "gov",
    }
)

# [1차]: http/https/www로 시작하는 웹 URL을 탐지하는 사전 컴파일 정규식입니다.
# [2차]: 본문에 섞여 들어온 인터넷 링크 주소를 한 방에 찾아내는 스캐너입니다.
URL_PATTERN = re.compile(r"https?://\S+|www\.\S+")
# [1차]: user@domain.tld 형식의 이메일 주소를 탐지하는 사전 컴파일 정규식입니다.
# [2차]: 개인정보나 서명에 들어있는 이메일 주소를 찾아 지우는 스캐너입니다.
EMAIL_PATTERN = re.compile(r"\b[\w\.-]+@[\w\.-]+\.\w+\b")
# [1차]: 영문 소문자(a-z)와 공백(\s)을 제외한 모든 숫자·특수문자를 탐지합니다.
# [2차]: 순수 영어 알파벳과 띄어쓰기 빼고는 전부 먼지로 간주해 털어내는 빗자루입니다.
NON_ALPHA_PATTERN = re.compile(r"[^a-z\s]")
# [1차]: 연속된 공백/탭/줄바꿈을 단일 공백으로 합치기 위한 정규식입니다.
# [2차]: 띄어쓰기가 여러 칸 벌어진 곳을 딱 한 칸으로 가지런히 정리하는 다리미입니다.
WHITESPACE_PATTERN = re.compile(r"\s+")


class TextPreprocessor:
    """Deterministic English text cleaner and tokenizer for BoW / TF-IDF."""

    def __init__(
        self,
        stopwords: Optional[Iterable[str]] = None,
        min_token_len: int = 2,
    ) -> None:
        # [1차]: 사용자 지정 불용어가 있으면 소문자 frozenset으로 변환하고, 없으면 기본 사전을 씁니다.
        # [2차]: 별도 금지어 명단을 주면 그걸 쓰고, 안 주면 기본 금지어 사전을 장착합니다.
        self.stopwords: FrozenSet[str] = (
            frozenset(word.lower() for word in stopwords)
            if stopwords is not None
            else DEFAULT_ENGLISH_STOPWORDS
        )
        # [1차]: 최소 토큰 길이를 1 이상 정수로 보정하여 저장합니다.
        # [2차]: 너무 짧은 글자 조각을 거를 최소 글자 수 기준을 세팅합니다.
        self.min_token_len: int = max(1, int(min_token_len))

    def clean_text(self, text: str) -> str:
        """Lowercase text and strip URLs, emails, digits, and punctuation."""
        # [1차]: 빈 문자열이나 문자열이 아닌 입력이 들어오면 즉시 빈 문자열을 반환합니다.
        # [2차]: 세탁기에 넣을 빨래가 비어 있으면 돌리지 않고 바로 빈 바구니를 돌려줍니다.
        if not text or not isinstance(text, str):
            return ""
        # [1차]: 모든 영문 대문자를 소문자로 통일합니다(NASA -> nasa).
        # [2차]: 같은 단어인데 대문자·소문자가 달라서 남남 취급받는 일을 막습니다.
        lowered = text.lower()
        # [1차]: URL 문자열을 공백으로 치환해 제거합니다.
        # [2차]: 인터넷 주소 덩어리를 깔끔하게 지워냅니다.
        no_url = URL_PATTERN.sub(" ", lowered)
        # [1차]: 이메일 주소를 공백으로 치환해 제거합니다.
        # [2차]: 글에 남은 이메일 주소를 지워 개인정보와 노이즈를 없앱니다.
        no_email = EMAIL_PATTERN.sub(" ", no_url)
        # [1차]: 영문 소문자와 공백 이외의 숫자·기호를 공백으로 바꿉니다.
        # [2차]: 느낌표·쉼표·숫자 같은 잡티를 모두 털어내고 순수 영어 단어만 남깁니다.
        alpha_only = NON_ALPHA_PATTERN.sub(" ", no_email)
        # [1차]: 연속 공백을 하나로 합치고 양 끝 공백을 제거합니다.
        # [2차]: 단어가 지워지며 생긴 듬성듬성한 빈칸을 한 칸씩 가지런히 모읍니다.
        normalized = WHITESPACE_PATTERN.sub(" ", alpha_only).strip()
        return normalized

    def tokenize(self, text: str) -> List[str]:
        """Clean text, split on whitespace, and filter short tokens and stopwords."""
        # [1차]: 먼저 텍스트 정제 파이프라인을 수행합니다.
        # [2차]: 단어를 쪼개기 전에 먼저 깨끗하게 세탁부터 합니다.
        cleaned = self.clean_text(text)
        # [1차]: 정제 결과가 비어 있으면 빈 토큰 리스트를 반환합니다.
        # [2차]: 세탁 후 남은 글자가 하나도 없으면 빈 목록을 돌려줍니다.
        if not cleaned:
            return []
        # [1차]: 공백 분할 후 최소 길이 이상이며 불용어에 속하지 않는 토큰만 남깁니다.
        # [2차]: 띄어쓰기대로 단어를 자른 뒤, 1글자 조각과 흔한 껍데기 단어(불용어)를 체로 걸러냅니다.
        tokens = [
            token
            for token in cleaned.split(" ")
            if len(token) >= self.min_token_len and token not in self.stopwords
        ]
        return tokens

    def preprocess_corpus(self, texts: Sequence[str]) -> List[List[str]]:
        """Tokenize every document in a corpus."""
        # [1차]: 말뭉치의 모든 문서에 tokenize()를 적용하여 2차원 토큰 리스트를 반환합니다.
        # [2차]: 수천 개의 문서를 컨베이어 벨트에 태워 한꺼번에 단어 꾸러미로 변환합니다.
        return [self.tokenize(doc) for doc in texts]
