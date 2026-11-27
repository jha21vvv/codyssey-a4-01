"""Document classification experiment, evaluation metrics, and error analysis."""

# [1차]: 분류 평가 결과를 구조화하기 위해 dataclass를 임포트합니다.
# [2차]: 정확도·F1·혼동행렬·오답노트를 한 번에 담아 전달하는 성적표 양식입니다.
from dataclasses import dataclass
# [1차]: 결과 딕셔너리 및 시퀀스 타입 힌트를 임포트합니다.
# [2차]: 성적표 각 칸에 어떤 자료형이 들어가는지 적어두는 안내 라벨입니다.
from typing import Any, Dict, List, Sequence

# [1차]: 특성 행렬과 레이블 배열 처리를 위해 NumPy를 임포트합니다.
# [2차]: 분류 모델에 넣어줄 TF-IDF 숫자 표를 다루는 도구입니다.
import numpy as np
# [1차]: 기본선 선형 분류 모델(LogisticRegression)을 Scikit-learn에서 임포트합니다.
# [2차]: 단어 가중치를 보고 각 주제일 확률을 계산해 분류하는 선형 채점기입니다.
from sklearn.linear_model import LogisticRegression
# [1차]: 정확도, 클래스별 리포트, 혼동 행렬, F1 점수를 계산하는 평가 함수를 임포트합니다.
# [2차]: 시험 결과를 채점하고 과목별 점수와 오답 표를 뽑아주는 채점 도구 세트입니다.
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    f1_score,
)
# [1차]: 비교 대조군 모델인 Linear SVM(LinearSVC)을 임포트합니다.
# [2차]: 주제들 사이에 가장 넓은 안전 도로(마진)를 그어 경계를 나누는 또 다른 선형 분류기입니다.
from sklearn.svm import LinearSVC

# [1차]: 오분류 문서를 읽기 좋게 한 줄 요약으로 자르기 위해 make_snippet을 임포트합니다.
# [2차]: 틀린 문제를 오답노트에 적을 때 핵심 앞부분만 깔끔하게 발췌하는 가위입니다.
from src.search_engine import make_snippet


# [1차]: 분류 모델의 핵심 평가 지표와 오분류 샘플 목록을 보관하는 결과 데이터클래스입니다.
# [2차]: 모델 이름, 총점, 혼동 행렬, 오답 노트 10건을 한데 묶은 최종 성적표입니다.
@dataclass
class ClassificationResult:
    """Structured evaluation outputs for the TF-IDF classifier."""

    model_name: str
    accuracy: float
    macro_f1: float
    weighted_f1: float
    confusion_matrix: List[List[int]]
    target_names: List[str]
    per_class_report: Dict[str, Any]
    misclassified_samples: List[Dict[str, Any]]


def build_classifier(model_type: str = "logistic_regression", random_state: int = 42):
    """Instantiate baseline linear classifier (Logistic Regression or Linear SVM)."""
    # [1차]: logistic_regression 선택 시 충분한 수렴을 위해 max_iter=1000과 고정 시드로 생성합니다.
    # [2차]: 로지스틱 회귀 모델을 고르면 1,000번까지 꼼꼼히 공부하도록 설정해 꺼냅니다.
    if model_type == "logistic_regression":
        return LogisticRegression(max_iter=1000, random_state=random_state)
    # [1차]: linear_svm 선택 시 LinearSVC를 dual='auto'와 고정 시드로 생성합니다.
    # [2차]: 선형 SVM 모델을 고르면 데이터 크기에 맞춰 가장 빠른 풀이법을 자동 선택하게 꺼냅니다.
    if model_type == "linear_svm":
        return LinearSVC(random_state=random_state, dual="auto")
    # [1차]: 지원하지 않는 모델 이름이 들어오면 명확한 ValueError를 발생시킵니다.
    # [2차]: 지원하지 않는 모델 이름을 적으면 어떤 모델을 고를 수 있는지 안내하고 멈춥니다.
    raise ValueError(
        f"Unsupported model_type: {model_type}. Choose 'logistic_regression' or 'linear_svm'."
    )


def evaluate_classifier(
    X_train: np.ndarray,
    y_train: np.ndarray,
    X_test: np.ndarray,
    y_test: np.ndarray,
    test_doc_ids: Sequence[int],
    test_texts: Sequence[str],
    target_names: Sequence[str],
    model_type: str = "logistic_regression",
    random_state: int = 42,
    max_misclassified: int = 10,
) -> ClassificationResult:
    """Train classifier on TF-IDF features, compute metrics, and collect misclassified cases."""
    # [1차]: 지정된 모델 인스턴스를 생성하고, 학습 데이터(X_train, y_train)로 학습한 뒤 테스트 데이터를 예측합니다.
    # [2차]: 공부용 문제(80%)로 패턴을 익힌 뒤, 처음 보는 모의고사(20%)의 답안을 제출하게 합니다.
    clf = build_classifier(model_type=model_type, random_state=random_state)
    clf.fit(X_train, y_train)
    y_pred = clf.predict(X_test)

    # [1차]: 전체 정확도, Macro-F1(클래스 동등 평균), Weighted-F1(문서 수 가중 평균)을 계산합니다.
    # [2차]: 전체 정답률과 더불어 특정 과목만 잘 찍은 건 아닌지 균형 점수(F1)까지 함께 채점합니다.
    acc = float(accuracy_score(y_test, y_pred))
    macro_f1 = float(f1_score(y_test, y_pred, average="macro", zero_division=0))
    weighted_f1 = float(f1_score(y_test, y_pred, average="weighted", zero_division=0))
    # [1차]: 실제 정답(행) vs 예측(열)의 4×4 혼동 행렬과 카테고리별 상세 리포트를 생성합니다.
    # [2차]: 어떤 주제를 어떤 주제로 가장 많이 헷갈렸는지 한눈에 보여주는 오답 분포표를 만듭니다.
    cm = confusion_matrix(y_test, y_pred, labels=list(range(len(target_names))))
    report = classification_report(
        y_test,
        y_pred,
        target_names=list(target_names),
        output_dict=True,
        zero_division=0,
    )

    # [1차]: 실제 정답과 예측이 다른 오분류 문서를 최대 max_misclassified건 수집합니다.
    # [2차]: 모델이 틀린 문제들을 최대 10개까지 뽑아 실제 본문과 함께 오답노트에 기록합니다.
    misclassified: List[Dict[str, Any]] = []
    for idx, (true_y, pred_y) in enumerate(zip(y_test, y_pred)):
        if int(true_y) != int(pred_y):
            misclassified.append(
                {
                    "doc_id": int(test_doc_ids[idx]),
                    "true_label": target_names[int(true_y)],
                    "pred_label": target_names[int(pred_y)],
                    "text_snippet": make_snippet(test_texts[idx], max_chars=220),
                }
            )
            if len(misclassified) >= max_misclassified:
                break

    # [1차]: 소수점 4자리로 반올림된 지표와 혼동 행렬, 오분류 목록을 ClassificationResult로 반환합니다.
    # [2차]: 채점이 끝난 최종 성적표와 오답노트를 깔끔하게 묶어 반환합니다.
    return ClassificationResult(
        model_name=model_type,
        accuracy=round(acc, 4),
        macro_f1=round(macro_f1, 4),
        weighted_f1=round(weighted_f1, 4),
        confusion_matrix=cm.tolist(),
        target_names=list(target_names),
        per_class_report=report,
        misclassified_samples=misclassified,
    )
