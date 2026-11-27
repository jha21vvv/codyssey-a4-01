"""Configuration constants and dataclasses for the NLP pipeline."""

# [1차]: 불변 설정 객체를 간편하게 정의하기 위해 dataclass 데코레이터를 임포트합니다.
# [2차]: 레시피에 적힌 재료 계량표를 한 번에 깔끔하게 묶어 담는 도시락 틀을 가져옵니다.
from dataclasses import dataclass
# [1차]: OS에 독립적인 파일 경로 조작을 위해 pathlib.Path를 임포트합니다.
# [2차]: 윈도우(\)든 맥(/)이든 길 잃지 않고 폴더 주소를 찾아주는 내비게이션을 켭니다.
from pathlib import Path
# [1차]: 튜플 타입 힌트(Tuple)를 명시하기 위해 typing 모듈에서 임포트합니다.
# [2차]: "이 칸에는 문자열 여러 개가 고정 묶음으로 들어옵니다"라고 붙이는 이름표입니다.
from typing import Optional, Tuple

# [1차]: 현재 파일(src/config.py)의 두 단계 상위 디렉터리를 프로젝트 루트 경로로 계산합니다.
# [2차]: 주방 안의 계량표(src/config.py) 위치에서 두 번 뒤로 걸어 나와 가게 정문 주소를 찾습니다.
PROJECT_ROOT = Path(__file__).resolve().parent.parent
# [1차]: 생성될 다이어그램 PNG 파일들이 저장될 diagrams/ 폴더 경로를 정의합니다.
# [2차]: 완성된 도표 그림들을 모아둘 액자 보관함 위치를 정합니다.
DIAGRAMS_DIR = PROJECT_ROOT / "diagrams"
# [1차]: 실험 결과 JSON 파일이 저장될 artifacts/ 폴더 경로를 정의합니다.
# [2차]: 실험 성적표를 보관할 서류함 위치를 정합니다.
ARTIFACTS_DIR = PROJECT_ROOT / "artifacts"


# [1차]: frozen=True로 설정해 런타임 중 실수로 설정값이 변경되는 것을 막는 불변 데이터클래스입니다.
# [2차]: 요리 도중 누군가 소금 계량표를 멋대로 고치지 못하게 유리 덮개를 씌워둔 설정판입니다.
@dataclass(frozen=True)
class PipelineConfig:
    """Centralized configuration for dataset, preprocessing, TF-IDF, and classification."""

    # [1차]: 20 Newsgroups에서 불러올 4개 대상 카테고리 튜플입니다.
    # [2차]: 도서관의 20개 서가 중 그래픽·야구·의학·우주 4개 코너만 골라 담는 장바구니 목록입니다.
    categories: Tuple[str, ...] = (
        "comp.graphics",
        "rec.sport.baseball",
        "sci.med",
        "sci.space",
    )
    # [1차]: 헤더 제거 후 최소 20자 이상인 문서만 유효 문서로 남기는 하한선입니다.
    # [2차]: 내용 없이 한두 단어만 적힌 쪽지는 시험지에서 제외하는 최소 글자 수 기준입니다.
    min_doc_chars: int = 20
    # [1차]: 토큰화 시 유지할 단어의 최소 글자 수(2글자 이상)입니다.
    # [2차]: 'a', 'x'처럼 혼자서는 뜻이 없는 알파벳 조각을 걸러내는 체의 눈금 크기입니다.
    min_token_len: int = 2
    # [1차]: 최소 5개 이상의 문서에 등장한 단어만 어휘 사전에 포함합니다(오타·극희귀어 제거).
    # [2차]: 전체 책 중 최소 5권 이상에는 나와야 정식 색인 단어로 인정해주는 합격 커트라인입니다.
    min_df: int = 5
    # [1차]: 전체 문서의 85%를 초과해 등장하는 너무 흔한 단어는 어휘 사전에서 제외합니다.
    # [2차]: 거의 모든 책에 다 나오는 뻔한 단어는 구분에 도움이 안 되니 빼버리는 상한선입니다.
    max_df: float = 0.85
    # [1차]: 어휘 수 강제 상한을 두지 않아(None) sklearn 불안정 정렬 동률 문제를 원천 차단합니다.
    # [2차]: 합격 커트라인을 넘은 단어는 동점자 추첨 없이 전부 공평하게 사전에 등록합니다.
    max_features: Optional[int] = None
    # [1차]: TF에 로그 스케일(1+log(tf))을 적용할지 여부(False는 원시 빈도 사용)입니다.
    # [2차]: 단어가 10번 나오면 그대로 10점으로 칠지, 점수를 완만하게 깎을지 고르는 스위치입니다.
    sublinear_tf: bool = False
    # [1차]: IDF 분모/분자에 1을 더해 0 나눗셈을 방지하는 Smooth IDF 활성화 여부입니다.
    # [2차]: 분모가 0이 되어 계산기가 폭발하지 않도록 안전 쿠션(+1)을 넣는 옵션입니다.
    smooth_idf: bool = True
    # [1차]: 각 문서 벡터를 유클리드 길이 1.0으로 맞추는 L2 정규화 옵션입니다.
    # [2차]: 짧은 글과 긴 글이 공정하게 비교되도록 화살표 길이를 모두 1m로 통일합니다.
    norm: str = "l2"
    # [1차]: 전체 데이터 중 테스트 세트로 분리할 비율(20%, 즉 Train:Test = 8:2)입니다.
    # [2차]: 문제집 100쪽 중 80쪽은 공부용, 20쪽은 실전 모의고사용으로 떼어놓는 비율입니다.
    test_size: float = 0.2
    # [1차]: 매 실행마다 동일한 셔플 및 모델 결과를 얻기 위한 난수 시드 고정값입니다.
    # [2차]: 주사위를 몇 번을 굴려도 똑같은 순서로 나오게 만드는 실험 재현용 열쇠 번호입니다.
    random_state: int = 42
    # [1차]: 검색 엔진이 기본으로 반환할 상위 유사 문서 개수(Top-5)입니다.
    # [2차]: 검색 결과 화면에 기본으로 보여줄 1등~5등 추천 목록 개수입니다.
    default_top_k: int = 5
    # [1차]: 검색 결과 미리보기(스니펫)로 잘라 보여줄 최대 문자 수입니다.
    # [2차]: 긴 기사를 한 줄 요약처럼 160자까지만 잘라 보여주는 미리보기 창 크기입니다.
    snippet_chars: int = 160
    # [1차]: 기본 분류 모델 종류('logistic_regression' 또는 'linear_svm')입니다.
    # [2차]: 우편물을 자동 분류할 기본 기계 모델 이름입니다.
    classifier_type: str = "logistic_regression"
    # [1차]: 20 Newsgroups 로드 시 제거할 메타데이터 영역(헤더·푸터·인용구)입니다.
    # [2차]: 편지 봉투(보낸 사람 주소)를 보고 컨닝하지 못하게 알맹이 본문만 남기는 옵션입니다.
    remove_parts: Tuple[str, ...] = ("headers", "footers", "quotes")
    # [1차]: NumPy 구현체와 Scikit-learn 결과 간 허용 최대 절대 오차(1e-6)입니다.
    # [2차]: 내 손계산과 정답지 계산기의 차이가 0.000001 미만이면 합격으로 치는 기준선입니다.
    tolerance: float = 1e-6


# [1차]: 프로젝트 전역에서 기본값으로 참조하는 불변 설정 인스턴스입니다.
# [2차]: 가게 벽에 걸어두고 모든 요리사가 공통으로 참고하는 표준 레시피 보드입니다.
DEFAULT_CONFIG = PipelineConfig()
