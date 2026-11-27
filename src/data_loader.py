"""Dataset loading, cleaning, and stratified train/test splitting."""

# [1차]: 데이터 묶음 구조체(DatasetBundle)를 정의하기 위해 dataclass를 임포트합니다.
# [2차]: 문서 번호·본문·정답을 한 상자에 담아 운반하는 택배 박스 틀을 가져옵니다.
from dataclasses import dataclass
# [1차]: 시퀀스 및 반환 튜플 타입 힌트를 위해 typing 모듈을 임포트합니다.
# [2차]: 함수 입구에 "어떤 모양의 데이터가 드나드는지" 적어두는 안내 표지판입니다.
from typing import List, Sequence, Tuple

# [1차]: 정수 레이블 배열 및 인덱스 배열 처리를 위해 NumPy를 임포트합니다.
# [2차]: 수천 개의 숫자를 한꺼번에 고속으로 다루는 숫자 계산판입니다.
import numpy as np
# [1차]: Scikit-learn 내장 20 Newsgroups 데이터셋 로더 함수를 임포트합니다.
# [2차]: 인터넷 뉴스그룹 아카이브에서 원하는 주제의 글을 꺼내오는 사서 로봇입니다.
from sklearn.datasets import fetch_20newsgroups
# [1차]: 클래스 비율을 유지(stratify)하며 Train/Test를 나누는 함수를 임포트합니다.
# [2차]: 4개 과목 문제가 골고루 섞이도록 8:2로 시험지를 나눠주는 출제 위원입니다.
from sklearn.model_selection import train_test_split

# [1차]: 중앙 설정 객체와 기본 설정 상수를 임포트합니다.
# [2차]: 표준 레시피 보드에서 카테고리 목록과 최소 글자 수 기준을 읽어옵니다.
from src.config import DEFAULT_CONFIG, PipelineConfig


# [1차]: 정제 완료된 문서 ID, 텍스트, 정수 레이블, 카테고리명을 하나로 묶는 컨테이너입니다.
# [2차]: 손질이 끝난 문서들과 각 문서의 정답 이름표를 한데 담은 정리함입니다.
@dataclass
class DatasetBundle:
    """Container for cleaned documents, integer labels, and category names."""

    doc_ids: List[int]
    texts: List[str]
    labels: np.ndarray
    target_names: List[str]

    # [1차]: len(bundle) 호출 시 유효 문서 총 개수를 반환하는 매직 메서드입니다.
    # [2차]: 상자 안에 문서가 총 몇 장 들어있는지 바로 세어주는 카운터입니다.
    def __len__(self) -> int:
        return len(self.texts)


def filter_valid_documents(
    raw_texts: Sequence[str],
    raw_labels: Sequence[int],
    min_doc_chars: int = 20,
) -> Tuple[List[int], List[str], np.ndarray]:
    """Remove missing, whitespace-only, or overly short documents."""
    # [1차]: 필터링을 통과한 문서의 원본 인덱스, 정제 텍스트, 레이블을 모을 빈 리스트들입니다.
    # [2차]: 검수 합격 도장을 받은 문서만 따로 담을 3개의 빈 바구니를 준비합니다.
    doc_ids: List[int] = []
    texts: List[str] = []
    labels: List[int] = []

    # [1차]: 원본 텍스트와 레이블을 원본 순번(idx)과 함께 순회합니다.
    # [2차]: 문서 1번부터 끝번까지 한 장씩 꺼내어 불량 여부를 검사합니다.
    for idx, (text, label) in enumerate(zip(raw_texts, raw_labels)):
        # [1차]: 결측치(None)이거나 문자열 타입이 아닌 항목은 건너뜁니다.
        # [2차]: 아예 백지이거나 글자가 아닌 이상한 파일은 바로 탈락시킵니다.
        if text is None or not isinstance(text, str):
            continue
        # [1차]: 앞뒤 공백과 줄바꿈을 제거한 본문 문자열을 얻습니다.
        # [2차]: 문서 앞뒤의 쓸데없는 빈 여백을 가위로 깔끔하게 잘라냅니다.
        cleaned = text.strip()
        # [1차]: 본문 길이가 최소 기준(기본 20자) 미만이면 정보가 부족하므로 제외합니다.
        # [2차]: 헤더를 떼고 나니 "Thanks." 한 단어만 남은 빈약한 글은 제외합니다.
        if len(cleaned) < min_doc_chars:
            continue
        # [1차]: 검수를 통과한 문서의 원본 번호, 본문, 정수 레이블을 각각 추가합니다.
        # [2차]: 합격한 문서의 원래 번호표·본문·주제 번호를 바구니에 차곡차곡 넣습니다.
        doc_ids.append(idx)
        texts.append(cleaned)
        labels.append(int(label))

    # [1차]: 레이블 리스트를 NumPy int64 배열로 변환하여 튜플로 반환합니다.
    # [2차]: 모은 정답 번호들을 고속 계산용 NumPy 숫자 줄로 바꿔 함께 돌려줍니다.
    return doc_ids, texts, np.array(labels, dtype=np.int64)


def load_newsgroups_dataset(config: PipelineConfig = DEFAULT_CONFIG) -> DatasetBundle:
    """Fetch 20 Newsgroups subset, remove headers/footers/quotes, and drop empty docs."""
    # [1차]: 지정된 4개 카테고리의 전체(train+test) 문서를 헤더·푸터·인용구 제거 상태로 로드합니다.
    # [2차]: 도서관에서 4개 주제 글만 꺼내오되, 이메일 주소 같은 힌트 봉투는 미리 뜯어냅니다.
    raw = fetch_20newsgroups(
        subset="all",
        categories=list(config.categories),
        remove=config.remove_parts,
        shuffle=True,
        random_state=config.random_state,
    )
    # [1차]: 로드된 원본 문서에서 결측치 및 20자 미만 짧은 문서를 제거합니다.
    # [2차]: 꺼내온 글 중 내용이 텅 빈 불량 문서를 걸러내어 알짜 문서만 남깁니다.
    doc_ids, texts, labels = filter_valid_documents(
        raw.data,
        raw.target,
        min_doc_chars=config.min_doc_chars,
    )
    # [1차]: 정제된 결과를 DatasetBundle 인스턴스로 포장하여 반환합니다.
    # [2차]: 손질 완료된 문서·번호·정답·주제 이름을 한 상자에 담아 전달합니다.
    return DatasetBundle(
        doc_ids=doc_ids,
        texts=texts,
        labels=labels,
        target_names=list(raw.target_names),
    )


def split_dataset(
    bundle: DatasetBundle,
    test_size: float = 0.2,
    random_state: int = 42,
) -> Tuple[List[int], List[int], List[str], List[str], np.ndarray, np.ndarray]:
    """Perform a stratified 8:2 train/test split preserving original document IDs."""
    # [1차]: 0부터 문서 수-1까지의 정수 인덱스 배열을 생성합니다.
    # [2차]: 전체 문서에 임시 줄서기 번호(0번, 1번, 2번...)를 매깁니다.
    indices = np.arange(len(bundle.texts))
    # [1차]: stratify=bundle.labels로 4개 카테고리 비율을 동일하게 유지하며 8:2 분할합니다.
    # [2차]: 우주·야구·의학·그래픽 비율이 공부용과 시험용에 똑같이 들어가도록 공평하게 나눕니다.
    train_idx, test_idx = train_test_split(
        indices,
        test_size=test_size,
        random_state=random_state,
        stratify=bundle.labels,
    )
    # [1차]: 분할된 인덱스에 맞춰 원본 doc_id, 텍스트, 레이블을 각각 추출합니다.
    # [2차]: 나뉜 번호표대로 공부용 묶음과 시험용 묶음을 각각 따로 챙깁니다.
    train_ids = [bundle.doc_ids[i] for i in train_idx]
    test_ids = [bundle.doc_ids[i] for i in test_idx]
    train_texts = [bundle.texts[i] for i in train_idx]
    test_texts = [bundle.texts[i] for i in test_idx]
    y_train = bundle.labels[train_idx]
    y_test = bundle.labels[test_idx]
    # [1차]: 학습/테스트 ID, 텍스트, 레이블 6종 튜플을 반환합니다.
    # [2차]: 학습 세트와 평가 세트를 한 번에 반환해 다음 단계로 넘깁니다.
    return train_ids, test_ids, train_texts, test_texts, y_train, y_test
