"""Step-by-step X-ray demo showing how a document is cleaned, vectorized, classified, and matched."""

import argparse
import sys
from pathlib import Path
from typing import List, Optional, Tuple

import numpy as np

PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from src.classifier import build_classifier
from src.config import DEFAULT_CONFIG
from src.data_loader import load_newsgroups_dataset, split_dataset
from src.preprocessor import TextPreprocessor
from src.search_engine import CosineSearchEngine, make_snippet
from src.tfidf import NumpyTfidfVectorizer


def _configure_utf8_stdout() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def _prob_bar(prob: float, width: int = 24) -> str:
    filled = int(round(prob * width))
    return "█" * filled + "░" * (width - filled)


def trace_document(
    text: str,
    preprocessor: TextPreprocessor,
    vectorizer: NumpyTfidfVectorizer,
    clf,
    engine: CosineSearchEngine,
    target_names: List[str],
    doc_id: Optional[int] = None,
    true_label: Optional[str] = None,
    label_map: Optional[dict] = None,
) -> None:
    """Print a 5-step transparent pipeline trace for a single document."""
    sep = "=" * 78
    sub = "-" * 78
    print(f"\n{sep}")
    header_id = f"doc_id={doc_id}" if doc_id is not None else "사용자 입력 문서"
    header_true = f" | 실제 정답: {true_label}" if true_label else ""
    print(f"  [문서 처리 과정 X-Ray 시연] ({header_id}{header_true})")
    print(sep)

    # STEP 1: Raw document
    print("\n[STEP 1] 원본 문서 (Raw Text)")
    print(f"  \"{make_snippet(text, max_chars=260)}\"")

    # STEP 2: Cleaning & Tokenization
    cleaned = preprocessor.clean_text(text)
    raw_words = cleaned.split(" ") if cleaned else []
    kept_tokens = preprocessor.tokenize(text)
    removed_tokens = [w for w in raw_words if w not in kept_tokens]
    in_vocab = [t for t in kept_tokens if t in vectorizer.vocabulary_]
    oov_tokens = sorted(set(t for t in kept_tokens if t not in vectorizer.vocabulary_))

    print("\n[STEP 2] 전처리 & 토큰화 (정제 → 불용어/단글자 제거 → 어휘 사전 대조)")
    print(f"  • 정제 후 전체 단어 수 : {len(raw_words)}개")
    print(f"  • 제거된 불용어/단글자 : {len(removed_tokens)}개 (예: {removed_tokens[:8]})")
    print(f"  • 최종 유효 토큰 수    : {len(kept_tokens)}개 (사전 등록: {len(in_vocab)}개 / OOV 탈락: {len(oov_tokens)}개)")
    if oov_tokens:
        print(f"  • OOV(사전 미등록) 단어: {oov_tokens[:8]}")

    # STEP 3: NumPy TF-IDF calculation
    tfidf_vec = vectorizer.transform([kept_tokens])[0]
    nonzero_idx = np.where(tfidf_vec > 0)[0]

    print("\n[STEP 3] NumPy TF-IDF 가중치 계산 (상위 8개 핵심 단어)")
    if len(nonzero_idx) == 0:
        print("  (사전에 매칭되는 단어가 없어 영벡터 [0, 0, ...]가 생성되었습니다.)")
    else:
        ranked_terms = sorted(nonzero_idx, key=lambda j: -tfidf_vec[j])[:8]
        token_counts = {}
        for t in in_vocab:
            token_counts[t] = token_counts.get(t, 0) + 1
        raw_norm = float(
            np.linalg.norm(
                np.array([token_counts[vectorizer.feature_names_[j]] * vectorizer.idf_[j] for j in nonzero_idx])
            )
        )
        print(f"  {'단어(Token)':<16} | {'TF':>4} | {'Smooth IDF':>10} | {'Raw TF-IDF':>10} | {'L2 정규화 값':>11}")
        print(f"  {'-'*16}-+-{'-'*4}-+-{'-'*10}-+-{'-'*10}-+-{'-'*11}")
        for j in ranked_terms:
            term = vectorizer.feature_names_[j]
            tf_val = token_counts[term]
            idf_val = float(vectorizer.idf_[j])
            raw_val = tf_val * idf_val
            l2_val = float(tfidf_vec[j])
            print(f"  {term:<16} | {tf_val:>4d} | {idf_val:>10.4f} | {raw_val:>10.4f} | {l2_val:>11.4f}")
        print(f"  (문서 L2 노름 = {raw_norm:.4f} → 모든 원소를 {raw_norm:.4f}로 나누어 벡터 길이 = 1.0000 완성)")

    # STEP 4: Classification decision & per-word contribution
    probs = clf.predict_proba(tfidf_vec.reshape(1, -1))[0]
    pred_idx = int(np.argmax(probs))
    pred_label = target_names[pred_idx]

    print("\n[STEP 4] 분류 모델 판단 과정 (Logistic Regression 선형 결합 w·x + b)")
    for idx, name in enumerate(target_names):
        mark = " ◀ 최종 예측" if idx == pred_idx else ""
        print(f"  {name:<20} | {_prob_bar(float(probs[idx]))} | {probs[idx]*100:5.1f}%{mark}")

    if true_label is not None:
        verdict = "✅ 정답 일치!" if pred_label == true_label else "❌ 오분류 (BoW 한계 사례!)"
        print(f"  ▶ 판정 결과: 실제={true_label} / 예측={pred_label}  [{verdict}]")

    if len(nonzero_idx) > 0:
        weights = clf.coef_[pred_idx]
        contributions: List[Tuple[str, float, float, float]] = []
        for j in nonzero_idx:
            term = vectorizer.feature_names_[j]
            x_val = float(tfidf_vec[j])
            w_val = float(weights[j])
            contributions.append((term, x_val, w_val, x_val * w_val))
        contributions.sort(key=lambda item: -item[3])
        print(f"\n  [판단 근거] '{pred_label}' 예측에 가장 크게 기여한 단어 Top-5 (기여도 = TF-IDF × 모델 가중치 w):")
        print(f"  {'단어(Token)':<16} | {'TF-IDF(x)':>9} | {'모델 가중치(w)':>12} | {'기여도(x·w)':>11}")
        print(f"  {'-'*16}-+-{'-'*9}-+-{'-'*12}-+-{'-'*11}")
        for term, x_val, w_val, contrib in contributions[:5]:
            print(f"  {term:<16} | {x_val:>9.4f} | {w_val:>+12.4f} | {contrib:>+11.4f}")

    # STEP 5: Cosine similarity search
    print("\n[STEP 5] 코사인 유사도 기반 유사 문서 Top-3 (이 문서와 방향이 가장 비슷한 글)")
    sim_results = engine.search(text, top_k=4)
    shown = 0
    for score, sim_id, snippet in sim_results:
        if doc_id is not None and sim_id == doc_id:
            continue
        cat_str = f" ({label_map[sim_id]})" if label_map and sim_id in label_map else ""
        shown += 1
        print(f"  {shown}. [cos={score:.4f} | doc_id={sim_id}{cat_str}] {snippet[:95]}")
        if shown >= 3:
            break
    print(sub)


def main(argv: Optional[List[str]] = None) -> int:
    _configure_utf8_stdout()
    parser = argparse.ArgumentParser(description="Step-by-step document processing X-ray demo")
    parser.add_argument("--doc-id", type=int, default=None, help="Inspect a specific doc_id from 20 Newsgroups")
    parser.add_argument("--text", type=str, default=None, help="Inspect custom English text live")
    args = parser.parse_args(argv)

    bundle = load_newsgroups_dataset(DEFAULT_CONFIG)
    preprocessor = TextPreprocessor(min_token_len=DEFAULT_CONFIG.min_token_len)
    train_ids, test_ids, train_texts, test_texts, y_train, y_test = split_dataset(
        bundle,
        test_size=DEFAULT_CONFIG.test_size,
        random_state=DEFAULT_CONFIG.random_state,
    )

    train_tokens = preprocessor.preprocess_corpus(train_texts)
    vectorizer = NumpyTfidfVectorizer(
        min_df=DEFAULT_CONFIG.min_df,
        max_df=DEFAULT_CONFIG.max_df,
        max_features=DEFAULT_CONFIG.max_features,
        sublinear_tf=DEFAULT_CONFIG.sublinear_tf,
        smooth_idf=DEFAULT_CONFIG.smooth_idf,
        norm=DEFAULT_CONFIG.norm,
    )
    X_train = vectorizer.fit_transform(train_tokens)
    clf = build_classifier("logistic_regression", random_state=DEFAULT_CONFIG.random_state)
    clf.fit(X_train, y_train)

    all_tokens = preprocessor.preprocess_corpus(bundle.texts)
    all_matrix = vectorizer.transform(all_tokens)
    engine = CosineSearchEngine(
        preprocessor=preprocessor,
        vectorizer=vectorizer,
        doc_matrix=all_matrix,
        doc_ids=bundle.doc_ids,
        texts=bundle.texts,
        snippet_chars=120,
    )
    id_to_text = dict(zip(bundle.doc_ids, bundle.texts))
    id_to_label = {d: bundle.target_names[int(y)] for d, y in zip(bundle.doc_ids, bundle.labels)}

    if args.text is not None:
        trace_document(
            args.text, preprocessor, vectorizer, clf, engine, bundle.target_names, label_map=id_to_label
        )
        return 0

    if args.doc_id is not None:
        if args.doc_id not in id_to_text:
            print(f"Error: doc_id={args.doc_id} not found in filtered dataset.")
            return 1
        trace_document(
            id_to_text[args.doc_id],
            preprocessor,
            vectorizer,
            clf,
            engine,
            bundle.target_names,
            doc_id=args.doc_id,
            true_label=id_to_label[args.doc_id],
            label_map=id_to_label,
        )
        return 0

    # Default showcase: 1 clear correct test doc + 1 BoW-limitation misclassified test doc (doc_id=272)
    correct_id = test_ids[0]
    for tid, ty in zip(test_ids, y_test):
        vec = vectorizer.transform([preprocessor.tokenize(id_to_text[tid])])
        if int(clf.predict(vec)[0]) == int(ty) and len(id_to_text[tid]) >= 180:
            correct_id = tid
            break

    print("\n>>> [시연 1/2] 정상 분류 성공 사례 (테스트셋)")
    trace_document(
        id_to_text[correct_id],
        preprocessor,
        vectorizer,
        clf,
        engine,
        bundle.target_names,
        doc_id=correct_id,
        true_label=id_to_label[correct_id],
        label_map=id_to_label,
    )

    if 272 in id_to_text:
        print("\n>>> [시연 2/2] BoW 한계로 인한 오분류 사례 (테스트셋 doc_id=272)")
        trace_document(
            id_to_text[272],
            preprocessor,
            vectorizer,
            clf,
            engine,
            bundle.target_names,
            doc_id=272,
            true_label=id_to_label[272],
            label_map=id_to_label,
        )

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
