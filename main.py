"""CLI entry point and module-level search() API for the TF-IDF NLP system."""

# [1차]: 터미널 인자(--query, --topk, --run-all) 파싱을 위해 argparse를 임포트합니다.
# [2차]: 사용자가 터미널에 입력한 명령어 옵션을 알아듣는 안내 데스크입니다.
import argparse
# [1차]: 실험 결과를 JSON 파일로 저장하기 위해 json 모듈을 임포트합니다.
# [2차]: 실험 성적표를 다른 프로그램도 읽기 쉬운 표준 문서(JSON)로 저장하는 도구입니다.
import json
# [1차]: Windows 콘솔 UTF-8 출력 설정을 위해 sys 모듈을 임포트합니다.
# [2차]: 터미널 화면에 한글이 깨지지 않고 예쁘게 출력되도록 제어하는 시스템 도구입니다.
import sys
# [1차]: 함수 시그니처 타입 힌트를 위해 typing 모듈을 임포트합니다.
# [2차]: 함수의 입출력 규격을 명확히 적어두는 안내 라벨입니다.
from typing import Any, Dict, List, Optional, Tuple

# [1차]: 프로젝트 내부의 분류기, 설정, 데이터 로더, 전처리기, 검색 엔진, TF-IDF 모듈을 임포트합니다.
# [2차]: 주방(전처리)·도서관(TF-IDF)·나침반(검색)·우체국(분류) 담당자들을 한자리에 불러 모읍니다.
from src.classifier import evaluate_classifier
from src.config import ARTIFACTS_DIR, DEFAULT_CONFIG, PipelineConfig
from src.data_loader import load_newsgroups_dataset, split_dataset
from src.preprocessor import TextPreprocessor
from src.search_engine import CosineSearchEngine
from src.tfidf import NumpyTfidfVectorizer, verify_against_sklearn


# [1차]: search() 함수 반복 호출 시 매번 코퍼스를 재학습하지 않도록 엔진을 캐싱하는 전역 변수입니다.
# [2차]: 한 번 켜둔 검색 엔진을 메모리에 유지해 두 번째 검색부터는 0.01초 만에 답하게 하는 캐시입니다.
_CACHED_ENGINE: Optional[CosineSearchEngine] = None


def _configure_utf8_stdout() -> None:
    """Ensure UTF-8 console output on Windows terminals."""
    # [1차]: 표준 출력 스트림이 reconfigure를 지원하면 UTF-8 인코딩으로 재설정합니다.
    # [2차]: 윈도우 기본 콘솔(CP949)에서 한글이 깨지는 사고를 미리 막아주는 안전장치입니다.
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def build_search_engine(config: PipelineConfig = DEFAULT_CONFIG) -> CosineSearchEngine:
    """Load corpus, preprocess, fit NumPy TF-IDF, and build search engine."""
    # [1차]: 데이터 로드 → 전처리 → NumPy TF-IDF 행렬 구축 순으로 검색 엔진을 조립합니다.
    # [2차]: 책을 가져와 세탁하고 색인표를 만든 뒤, 바로 검색할 수 있는 엔진으로 조립합니다.
    bundle = load_newsgroups_dataset(config)
    preprocessor = TextPreprocessor(min_token_len=config.min_token_len)
    tokenized_docs = preprocessor.preprocess_corpus(bundle.texts)

    vectorizer = NumpyTfidfVectorizer(
        min_df=config.min_df,
        max_df=config.max_df,
        max_features=config.max_features,
        sublinear_tf=config.sublinear_tf,
        smooth_idf=config.smooth_idf,
        norm=config.norm,
    )
    doc_matrix = vectorizer.fit_transform(tokenized_docs)
    return CosineSearchEngine(
        preprocessor=preprocessor,
        vectorizer=vectorizer,
        doc_matrix=doc_matrix,
        doc_ids=bundle.doc_ids,
        texts=bundle.texts,
        snippet_chars=config.snippet_chars,
    )


def search(query: str, top_k: int = 5) -> List[Tuple[float, int, str]]:
    """Module-level search API matching signature search(query: str) -> List[(score, doc_id, text_snippet)]."""
    # [1차]: 최초 호출 시에만 검색 엔진을 생성해 전역 캐시에 보관하고, 이후에는 즉시 재사용합니다.
    # [2차]: 처음 검색할 때만 도서관 색인을 펼치고, 다음 질문부터는 펼쳐둔 책에서 바로 찾아줍니다.
    global _CACHED_ENGINE
    if _CACHED_ENGINE is None:
        _CACHED_ENGINE = build_search_engine(DEFAULT_CONFIG)
    return _CACHED_ENGINE.search(query, top_k=top_k)


def run_full_experiment(
    config: PipelineConfig = DEFAULT_CONFIG,
    save_json: bool = True,
) -> Dict[str, Any]:
    """Execute end-to-end preprocessing, TF-IDF verification, search, and classification."""
    # [1차]: 전체 데이터셋을 로드하고 모든 문서를 전처리(토큰화 + 불용어 제거)합니다.
    # [2차]: 3,799개 문서를 한꺼번에 불러와 깨끗한 단어 꾸러미로 손질합니다.
    bundle = load_newsgroups_dataset(config)
    preprocessor = TextPreprocessor(min_token_len=config.min_token_len)
    tokenized_all = preprocessor.preprocess_corpus(bundle.texts)

    # [1차]: 순수 NumPy TF-IDF를 학습하고 Scikit-learn TfidfVectorizer와 오차(< 1e-6)를 검증합니다.
    # [2차]: 우리가 만든 TF-IDF 계산기를 공식 정답지(Scikit-learn)와 대조해 정확도를 검산합니다.
    full_vectorizer = NumpyTfidfVectorizer(
        min_df=config.min_df,
        max_df=config.max_df,
        max_features=config.max_features,
        sublinear_tf=config.sublinear_tf,
        smooth_idf=config.smooth_idf,
        norm=config.norm,
    )
    verification = verify_against_sklearn(
        tokenized_all,
        full_vectorizer,
        tolerance=config.tolerance,
    )
    full_matrix = full_vectorizer.transform(tokenized_all)

    # [1차]: 4개 주제별 대표 쿼리로 코사인 유사도 Top-5 검색 데모를 실행합니다.
    # [2차]: 우주·야구·그래픽·의학 검색어를 하나씩 넣어 검색 엔진이 제 주제를 잘 찾는지 테스트합니다.
    engine = CosineSearchEngine(
        preprocessor=preprocessor,
        vectorizer=full_vectorizer,
        doc_matrix=full_matrix,
        doc_ids=bundle.doc_ids,
        texts=bundle.texts,
        snippet_chars=config.snippet_chars,
    )
    sample_queries = [
        "NASA space shuttle orbit launch satellite",
        "baseball pitcher home run batting average",
        "3D image rendering polygon ray tracing",
        "medical treatment patient disease doctor symptoms",
    ]
    search_demos = {
        q: [
            {"score": s, "doc_id": d, "text_snippet": snip}
            for s, d, snip in engine.search(q, top_k=config.default_top_k)
        ]
        for q in sample_queries
    }

    # [1차]: Stratified 8:2 분할 후 Data Leakage 방지를 위해 X_train에만 fit, X_test에는 transform만 수행합니다.
    # [2차]: 시험 문제(20%)의 단어를 미리 엿보지 않도록 공부용(80%)만으로 단어장을 따로 만듭니다.
    train_ids, test_ids, train_texts, test_texts, y_train, y_test = split_dataset(
        bundle,
        test_size=config.test_size,
        random_state=config.random_state,
    )
    train_tokens = preprocessor.preprocess_corpus(train_texts)
    test_tokens = preprocessor.preprocess_corpus(test_texts)

    clf_vectorizer = NumpyTfidfVectorizer(
        min_df=config.min_df,
        max_df=config.max_df,
        max_features=config.max_features,
        sublinear_tf=config.sublinear_tf,
        smooth_idf=config.smooth_idf,
        norm=config.norm,
    )
    X_train = clf_vectorizer.fit_transform(train_tokens)
    X_test = clf_vectorizer.transform(test_tokens)

    # [1차]: Logistic Regression과 Linear SVM 두 가지 선형 분류 모델을 동일 조건에서 평가합니다.
    # [2차]: 두 명의 분류 전문가에게 똑같은 시험지를 풀게 해 성적과 오답노트를 비교합니다.
    lr_result = evaluate_classifier(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        test_doc_ids=test_ids,
        test_texts=test_texts,
        target_names=bundle.target_names,
        model_type="logistic_regression",
        random_state=config.random_state,
        max_misclassified=10,
    )
    svm_result = evaluate_classifier(
        X_train=X_train,
        y_train=y_train,
        X_test=X_test,
        y_test=y_test,
        test_doc_ids=test_ids,
        test_texts=test_texts,
        target_names=bundle.target_names,
        model_type="linear_svm",
        random_state=config.random_state,
        max_misclassified=10,
    )

    # [1차]: 카테고리별 문서 분포와 모든 실험 결과를 하나의 딕셔너리로 종합합니다.
    # [2차]: 데이터 통계, 검산 결과, 검색 예시, 분류 성적표를 한 권의 결과 보고서로 묶습니다.
    class_counts = {
        name: int((bundle.labels == idx).sum())
        for idx, name in enumerate(bundle.target_names)
    }

    summary: Dict[str, Any] = {
        "dataset": {
            "name": "20 Newsgroups (4 categories)",
            "categories": bundle.target_names,
            "total_docs": len(bundle),
            "train_docs": len(train_ids),
            "test_docs": len(test_ids),
            "class_counts": class_counts,
        },
        "tfidf_verification": verification,
        "search_demos": search_demos,
        "classification": {
            "logistic_regression": {
                "accuracy": lr_result.accuracy,
                "macro_f1": lr_result.macro_f1,
                "weighted_f1": lr_result.weighted_f1,
                "confusion_matrix": lr_result.confusion_matrix,
                "per_class_report": lr_result.per_class_report,
                "misclassified_samples": lr_result.misclassified_samples,
            },
            "linear_svm": {
                "accuracy": svm_result.accuracy,
                "macro_f1": svm_result.macro_f1,
                "weighted_f1": svm_result.weighted_f1,
                "confusion_matrix": svm_result.confusion_matrix,
                "per_class_report": svm_result.per_class_report,
                "misclassified_samples": svm_result.misclassified_samples,
            },
        },
    }

    # [1차]: save_json=True이면 artifacts/experiment_results.json 파일로 직렬화하여 저장합니다.
    # [2차]: 완성된 결과 보고서를 나중에 차트 그리기와 검증 러너가 읽을 수 있게 파일로 저장합니다.
    if save_json:
        ARTIFACTS_DIR.mkdir(parents=True, exist_ok=True)
        out_path = ARTIFACTS_DIR / "experiment_results.json"
        out_path.write_text(
            json.dumps(summary, indent=2, ensure_ascii=False),
            encoding="utf-8",
        )

    return summary


def parse_args(argv: Optional[List[str]] = None) -> argparse.Namespace:
    """Parse CLI arguments for document search or full experiment execution."""
    # [1차]: --query, --topk, --run-all 옵션을 등록하는 ArgumentParser를 구성합니다.
    # [2차]: 터미널에서 어떤 스위치를 켤 수 있는지 메뉴판을 정의합니다.
    parser = argparse.ArgumentParser(
        description="NumPy TF-IDF Document Search & Classification System"
    )
    parser.add_argument(
        "--query",
        type=str,
        default=None,
        help="Search query text (e.g., 'NASA space shuttle orbit')",
    )
    parser.add_argument(
        "--topk",
        type=int,
        default=DEFAULT_CONFIG.default_top_k,
        help="Number of top similar documents to return (default: 5)",
    )
    parser.add_argument(
        "--run-all",
        action="store_true",
        help="Run full verification, search demos, and classification benchmark",
    )
    return parser.parse_args(argv)


def main(argv: Optional[List[str]] = None) -> int:
    """Main CLI dispatcher."""
    # [1차]: 한글 출력 인코딩을 보장하고 CLI 인자를 파싱합니다.
    # [2차]: 콘솔 한글 깨짐 방지 스위치를 켜고 사용자의 명령을 읽습니다.
    _configure_utf8_stdout()
    args = parse_args(argv)

    # [1차]: --run-all 플래그가 켜져 있으면 전체 검증·검색·분류 실험을 실행하고 요약을 출력합니다.
    # [2차]: 전체 실험 버튼을 눌렀으면 모든 실험을 돌리고 핵심 성적표를 화면에 보여줍니다.
    if args.run_all:
        summary = run_full_experiment(DEFAULT_CONFIG, save_json=True)
        ver = summary["tfidf_verification"]
        lr = summary["classification"]["logistic_regression"]
        svm = summary["classification"]["linear_svm"]
        print("=" * 68)
        print("TF-IDF Document Search & Classification — Full Experiment Summary")
        print("=" * 68)
        print(f"Dataset       : {summary['dataset']['name']} ({summary['dataset']['total_docs']} docs)")
        print(f"TF-IDF Matrix : {ver['matrix_shape']} | Vocab Match: {ver['vocab_match']}")
        print(f"Max Abs Diff  : {ver['max_abs_diff']:.3e} (Tolerance: {ver['tolerance']:.1e}) -> {'PASS' if ver['passed'] else 'FAIL'}")
        print(f"LogisticReg   : Accuracy={lr['accuracy']:.4f}, Macro-F1={lr['macro_f1']:.4f}")
        print(f"LinearSVC     : Accuracy={svm['accuracy']:.4f}, Macro-F1={svm['macro_f1']:.4f}")
        print(f"Saved JSON    : {ARTIFACTS_DIR / 'experiment_results.json'}")
        return 0

    # [1차]: --query 인자가 주어지면 search()를 호출해 Top-K 문서를 번호와 함께 출력합니다.
    # [2차]: 검색어를 입력했으면 가장 비슷한 문서 5개를 순위·점수·요약문과 함께 보여줍니다.
    if args.query is not None:
        results = search(args.query, top_k=args.topk)
        print(f"\n[Search Query] \"{args.query}\" (Top-{args.topk})")
        print("-" * 68)
        if not results:
            print("No matching documents found (empty query or all tokens OOV/stopwords).")
            return 0
        for rank, (score, doc_id, snippet) in enumerate(results, start=1):
            print(f"{rank}. [score={score:.4f} | doc_id={doc_id}] {snippet}")
        return 0

    # [1차]: 아무 인자도 주지 않으면 간단한 사용법을 안내하고 정상 종료(0)합니다.
    # [2차]: 빈손으로 실행하면 어떤 옵션을 넣어야 하는지 친절히 안내합니다.
    print("Use --query \"...\" --topk 5 or --run-all. Run with -h for help.")
    return 0


# [1차]: 스크립트가 직접 실행될 때만 main()을 호출하고 반환 코드를 종료 상태로 전달합니다.
# [2차]: 다른 파일에서 search() 함수만 빌려 쓸 때는 터미널 출력이 멋대로 실행되지 않게 막아줍니다.
if __name__ == "__main__":
    raise SystemExit(main())
