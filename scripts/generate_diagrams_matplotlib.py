"""Generate high-resolution architecture, theory, and experiment result diagrams via Matplotlib."""

import json
import sys
from pathlib import Path
from typing import Any, Dict

import matplotlib
matplotlib.use("Agg")
import matplotlib.patches as patches
import matplotlib.pyplot as plt
import numpy as np


PROJECT_ROOT = Path(__file__).resolve().parent.parent
DIAGRAMS_DIR = PROJECT_ROOT / "diagrams"
RESULTS_PATH = PROJECT_ROOT / "artifacts" / "experiment_results.json"


def _setup_korean_font() -> None:
    """Configure Korean-capable font on Windows/macOS/Linux with clean minus signs."""
    plt.rcParams["axes.unicode_minus"] = False
    for font_name in ("Malgun Gothic", "AppleGothic", "NanumGothic", "DejaVu Sans"):
        try:
            matplotlib.font_manager.findfont(font_name, fallback_to_default=False)
            plt.rcParams["font.family"] = font_name
            return
        except ValueError:
            continue
    plt.rcParams["font.family"] = "DejaVu Sans"


def _load_results() -> Dict[str, Any]:
    if not RESULTS_PATH.exists():
        raise FileNotFoundError(
            f"Experiment results not found at {RESULTS_PATH}. Run `python main.py --run-all` first."
        )
    return json.loads(RESULTS_PATH.read_text(encoding="utf-8"))


def generate_01_system_architecture() -> None:
    """01: End-to-end TF-IDF search & classification system architecture."""
    fig, ax = plt.subplots(figsize=(13, 6.5), dpi=200)
    ax.set_xlim(0, 13)
    ax.set_ylim(0, 6.5)
    ax.axis("off")

    ax.text(
        6.5, 6.05,
        "TF-IDF 기반 문서 검색 및 분류 시스템 아키텍처 (System Architecture)",
        ha="center", va="center", fontsize=15, fontweight="bold", color="#1B2A4A",
    )

    def draw_box(x, y, w, h, title, body, fc, ec):
        box = patches.FancyBboxPatch(
            (x, y), w, h, boxstyle="round,pad=0.12,rounding_size=0.15",
            facecolor=fc, edgecolor=ec, linewidth=2.0,
        )
        ax.add_patch(box)
        ax.text(x + w / 2, y + h - 0.32, title, ha="center", va="center",
                fontsize=10.5, fontweight="bold", color="#1B2A4A")
        ax.text(x + w / 2, y + h / 2 - 0.18, body, ha="center", va="center",
                fontsize=8.8, color="#2C3E50", linespacing=1.35)

    def draw_arrow(x1, y1, x2, y2, label=""):
        ax.annotate(
            "", xy=(x2, y2), xytext=(x1, y1),
            arrowprops=dict(arrowstyle="-|>", color="#34495E", lw=2.0, mutation_scale=16),
        )
        if label:
            ax.text((x1 + x2) / 2, (y1 + y2) / 2 + 0.22, label,
                    ha="center", va="center", fontsize=8.3, color="#34495E", fontweight="bold")

    draw_box(0.4, 3.6, 2.5, 1.7, "1. 데이터 로더", "src/data_loader.py\n20 Newsgroups (4개 주제)\n헤더/푸터/인용구 제거\n결측치 및 20자 미만 삭제", "#EBF5FB", "#2980B9")
    draw_box(3.5, 3.6, 2.5, 1.7, "2. 텍스트 전처리기", "src/preprocessor.py\n소문자 변환 · URL/이메일 제거\n영문자 정규식 토큰화\n불용어(Stopwords) 필터링", "#E8F8F5", "#16A085")
    draw_box(6.6, 3.6, 2.7, 1.7, "3. NumPy TF-IDF 엔진", "src/tfidf.py (순수 NumPy)\nTF 행렬 × Smooth IDF\nL2 행 벡터 정규화\nmin_df=5, max_df=0.85", "#FEF9E7", "#D4AC0D")
    draw_box(10.0, 4.3, 2.6, 1.4, "4A. Scikit-learn 검증", "verify_against_sklearn()\n동일 파라미터 비교\n최대 오차 < 1e-6 PASS", "#FDEDEC", "#C0392B")
    draw_box(10.0, 2.35, 2.6, 1.55, "4B. 코사인 검색 엔진", "src/search_engine.py\nNumPy 내적 기반 유사도\n동률 doc_id 안정 정렬\nTop-5 스니펫 반환", "#F4ECF7", "#8E44AD")
    draw_box(10.0, 0.4, 2.6, 1.55, "4C. 문서 분류 실험", "src/classifier.py\nTrain/Test 8:2 분리\nLogisticReg / LinearSVC\n혼동 행렬 & 오분류 분석", "#EAFAF1", "#27AE60")
    draw_box(3.5, 0.85, 5.8, 1.45, "5. 진입점 및 자동화 도구 (CLI / API / Verifier)", "main.py (--query \"...\" --topk 5 / --run-all / search() 함수)\ntests/test_pipeline.py (18개 초고속 단위 테스트) · scripts/verify_requirements.py", "#F2F4F4", "#5D6D7E")

    draw_arrow(2.95, 4.45, 3.45, 4.45)
    draw_arrow(6.05, 4.45, 6.55, 4.45)
    draw_arrow(9.35, 4.95, 9.95, 5.0)
    draw_arrow(9.35, 4.45, 9.95, 3.35)
    draw_arrow(9.35, 3.95, 9.95, 1.45)
    draw_arrow(6.4, 2.35, 6.4, 3.55, "설정/호출")

    fig.tight_layout()
    fig.savefig(DIAGRAMS_DIR / "01_system_architecture.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def generate_02_tfidf_math_pipeline() -> None:
    """02: Concrete numeric walkthrough of TF -> IDF -> TF-IDF -> L2 Normalization."""
    fig, axes = plt.subplots(1, 4, figsize=(14, 4.6), dpi=200)
    fig.suptitle(
        "NumPy TF-IDF 행렬 계산 4단계 원리 (예시: 3개 문서 × 3개 단어)",
        fontsize=14, fontweight="bold", color="#1B2A4A", y=1.02,
    )

    docs = ["Doc 1\n(rocket×2,\nspace×1)", "Doc 2\n(space×1,\norbit×1)", "Doc 3\n(baseball×2)"]
    terms = ["rocket", "space", "baseball"]

    tf = np.array([[2.0, 1.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 2.0]])
    df = np.array([1.0, 2.0, 1.0])
    idf = np.log((1.0 + 3.0) / (1.0 + df)) + 1.0
    raw_tfidf = tf * idf
    norms = np.linalg.norm(raw_tfidf, axis=1, keepdims=True)
    l2_tfidf = raw_tfidf / norms

    panels = [
        ("① TF 행렬\n(문서 내 출현 횟수)", tf, "Blues", "{:.0f}"),
        ("② Smooth IDF\nlog((1+N)/(1+df))+1", np.tile(idf, (3, 1)), "Oranges", "{:.2f}"),
        ("③ 원시 TF-IDF\n(TF × IDF 원소곱)", raw_tfidf, "Greens", "{:.2f}"),
        ("④ L2 정규화 완료\n(각 행의 길이 = 1.0)", l2_tfidf, "Purples", "{:.2f}"),
    ]

    for ax, (title, mat, cmap, fmt) in zip(axes, panels):
        im = ax.imshow(mat, cmap=cmap, aspect="auto", vmin=0, vmax=max(mat.max(), 1.0) * 1.15)
        ax.set_title(title, fontsize=10.5, fontweight="bold", pad=10, color="#1B2A4A")
        ax.set_xticks(range(len(terms)))
        ax.set_xticklabels(terms, fontsize=9.5, fontweight="bold")
        ax.set_yticks(range(len(docs)))
        ax.set_yticklabels(docs if ax is axes[0] else ["", "", ""], fontsize=8.5)
        for i in range(mat.shape[0]):
            for j in range(mat.shape[1]):
                val = mat[i, j]
                color = "white" if val > mat.max() * 0.65 else "#1B2A4A"
                ax.text(j, i, fmt.format(val), ha="center", va="center",
                        fontsize=10.5, fontweight="bold", color=color)

    fig.tight_layout()
    fig.savefig(DIAGRAMS_DIR / "02_tfidf_math_pipeline.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def generate_03_cosine_similarity_geometry() -> None:
    """03: Geometric intuition of cosine similarity between query and documents."""
    fig, ax = plt.subplots(figsize=(8.2, 6.2), dpi=200)
    ax.set_xlim(-0.08, 1.18)
    ax.set_ylim(-0.08, 1.18)
    ax.set_aspect("equal")
    ax.grid(True, linestyle="--", alpha=0.4)

    # Unit quarter-circle (L2 normalized vectors live on radius 1)
    theta = np.linspace(0, np.pi / 2, 200)
    ax.plot(np.cos(theta), np.sin(theta), color="#BDC3C7", linestyle=":", linewidth=2.0, label="L2 정규화 단위 원 (길이 = 1.0)")

    vectors = [
        (np.array([0.89, 0.45]), "#E74C3C", "쿼리 벡터 Q: 'NASA rocket orbit'"),
        (np.array([0.96, 0.28]), "#2980B9", "우주 문서 D1 (sci.space) → cos(θ₁) = 0.98"),
        (np.array([0.18, 0.98]), "#27AE60", "야구 문서 D2 (rec.sport.baseball) → cos(θ₂) = 0.60"),
    ]
    for vec, color, label in vectors:
        vec = vec / np.linalg.norm(vec)
        ax.annotate(
            "", xy=(vec[0], vec[1]), xytext=(0, 0),
            arrowprops=dict(arrowstyle="-|>", color=color, lw=3.0, mutation_scale=18),
        )
        ax.scatter([vec[0]], [vec[1]], color=color, s=55, zorder=5, label=label)

    ax.text(0.95, 0.22, "D1\n(매우 유사)", color="#2980B9", fontsize=9.5, fontweight="bold")
    ax.text(0.86, 0.49, "Q (쿼리)", color="#E74C3C", fontsize=9.5, fontweight="bold")
    ax.text(0.21, 0.96, "D2\n(주제 상이)", color="#27AE60", fontsize=9.5, fontweight="bold")

    # Angle arcs
    arc1 = patches.Arc((0, 0), 0.55, 0.55, angle=0, theta1=16, theta2=27, color="#2980B9", lw=2.2)
    arc2 = patches.Arc((0, 0), 0.35, 0.35, angle=0, theta1=27, theta2=79, color="#27AE60", lw=2.2)
    ax.add_patch(arc1)
    ax.add_patch(arc2)
    ax.text(0.30, 0.11, "θ₁ (작은 각도)", color="#2980B9", fontsize=9, fontweight="bold")
    ax.text(0.16, 0.24, "θ₂ (큰 각도)", color="#27AE60", fontsize=9, fontweight="bold")

    ax.set_xlabel("축 1: '우주/로켓' 관련 TF-IDF 가중치", fontsize=10.5, fontweight="bold")
    ax.set_ylabel("축 2: '야구/스포츠' 관련 TF-IDF 가중치", fontsize=10.5, fontweight="bold")
    ax.set_title("코사인 유사도의 기하학적 원리 (단위 벡터 내적 = cos θ)", fontsize=13, fontweight="bold", color="#1B2A4A", pad=12)
    ax.legend(loc="lower left", bbox_to_anchor=(0.0, -0.24), frameon=True, fontsize=9)

    fig.tight_layout()
    fig.savefig(DIAGRAMS_DIR / "03_cosine_similarity_geometry.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def generate_04_confusion_matrix(results: Dict[str, Any]) -> None:
    """04: Real 4x4 Confusion Matrix heatmap from Logistic Regression test predictions."""
    lr = results["classification"]["logistic_regression"]
    cm = np.array(lr["confusion_matrix"])
    names = results["dataset"]["categories"]
    short_names = [n.split(".")[-1] for n in names]

    fig, ax = plt.subplots(figsize=(7.5, 6.2), dpi=200)
    im = ax.imshow(cm, cmap="Blues", aspect="auto")
    cbar = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.04)
    cbar.set_label("문서 수 (개)", fontsize=10)

    ax.set_xticks(range(len(short_names)))
    ax.set_yticks(range(len(short_names)))
    ax.set_xticklabels(names, rotation=20, ha="right", fontsize=9.5, fontweight="bold")
    ax.set_yticklabels(names, fontsize=9.5, fontweight="bold")
    ax.set_xlabel("모델 예측 카테고리 (Predicted Label)", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_ylabel("실제 정답 카테고리 (True Label)", fontsize=11, fontweight="bold", labelpad=8)
    ax.set_title(
        f"TF-IDF + Logistic Regression 혼동 행렬\n(Accuracy={lr['accuracy']:.4f}, Macro-F1={lr['macro_f1']:.4f})",
        fontsize=12.5, fontweight="bold", color="#1B2A4A", pad=12,
    )

    thresh = cm.max() * 0.55
    for i in range(cm.shape[0]):
        for j in range(cm.shape[1]):
            row_sum = cm[i].sum()
            pct = (cm[i, j] / row_sum * 100.0) if row_sum > 0 else 0.0
            color = "white" if cm[i, j] > thresh else "#1B2A4A"
            ax.text(j, i, f"{cm[i, j]}\n({pct:.1f}%)", ha="center", va="center",
                    fontsize=10, fontweight="bold", color=color)

    fig.tight_layout()
    fig.savefig(DIAGRAMS_DIR / "04_confusion_matrix.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def generate_05_bow_limitation_comparison() -> None:
    """05: Educational diagram illustrating why BoW fails on word order & polysemy."""
    fig, ax = plt.subplots(figsize=(12, 5.2), dpi=200)
    ax.set_xlim(0, 12)
    ax.set_ylim(0, 5.2)
    ax.axis("off")

    ax.text(6.0, 4.8, "BoW(Bag of Words) 방식의 핵심 한계: 어순 상실과 다의어 혼동",
            ha="center", va="center", fontsize=14, fontweight="bold", color="#1B2A4A")

    # Left panel: Word order loss
    box_l = patches.FancyBboxPatch((0.3, 0.5), 5.4, 3.8, boxstyle="round,pad=0.12", facecolor="#FDEDEC", edgecolor="#C0392B", lw=2)
    ax.add_patch(box_l)
    ax.text(3.0, 3.95, "한계 1: 어순(Word Order)과 문맥 완전 무시", ha="center", fontsize=11, fontweight="bold", color="#922B21")
    ax.text(3.0, 3.2, "문장 A: \"Dog bites man\" (개가 사람을 물었다)\n문장 B: \"Man bites dog\" (사람이 개를 물었다)", ha="center", fontsize=9.5, color="#1B2A4A", linespacing=1.5)
    ax.text(3.0, 2.2, "▼ BoW 단어 주머니 변환 결과 ▼", ha="center", fontsize=9.5, fontweight="bold", color="#C0392B")
    ax.text(3.0, 1.35, "A 벡터 = {dog: 1, bites: 1, man: 1}\nB 벡터 = {dog: 1, bites: 1, man: 1}\n→ 코사인 유사도 = 1.0000 (완전 동일 판정!)", ha="center", fontsize=9.5, fontweight="bold", color="#2C3E50", linespacing=1.45)

    # Right panel: Polysemy / Domain overlap
    box_r = patches.FancyBboxPatch((6.3, 0.5), 5.4, 3.8, boxstyle="round,pad=0.12", facecolor="#FEF9E7", edgecolor="#D4AC0D", lw=2)
    ax.add_patch(box_r)
    ax.text(9.0, 3.95, "한계 2: 다의어(Polysemy) 및 주제 간 공유 어휘", ha="center", fontsize=11, fontweight="bold", color="#9A7D0A")
    ax.text(9.0, 3.15, "단어 'image / scan / graphics' 동시 출현\n• 의료(sci.med): MRI 뇌 스캔 영상(image)\n• 그래픽(comp.graphics): 3D 렌더링 이미지(image)", ha="center", fontsize=9.2, color="#1B2A4A", linespacing=1.45)
    ax.text(9.0, 2.05, "▼ TF-IDF 단일 열(Column) 충돌 ▼", ha="center", fontsize=9.5, fontweight="bold", color="#B7950B")
    ax.text(9.0, 1.2, "주변 문맥을 보지 않고 'image' 빈도만 계산\n→ 의료 영상 글이 comp.graphics로 오분류!\n(해결책: N-gram, Word2Vec, Transformer/BERT)", ha="center", fontsize=9.3, fontweight="bold", color="#2C3E50", linespacing=1.45)

    fig.tight_layout()
    fig.savefig(DIAGRAMS_DIR / "05_bow_limitation_comparison.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def generate_06_classification_metrics(results: Dict[str, Any]) -> None:
    """06: Real per-class Precision/Recall/F1 + Logistic Regression vs LinearSVC comparison."""
    names = results["dataset"]["categories"]
    lr = results["classification"]["logistic_regression"]
    svm = results["classification"]["linear_svm"]

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13, 5.2), dpi=200)
    fig.suptitle("TF-IDF 문서 분류 성능 벤치마크 (20 Newsgroups 4개 카테고리, 8:2 분할)",
                 fontsize=13.5, fontweight="bold", color="#1B2A4A")

    # Left: Per-class metrics (Logistic Regression)
    x = np.arange(len(names))
    w = 0.25
    prec = [lr["per_class_report"][n]["precision"] for n in names]
    rec = [lr["per_class_report"][n]["recall"] for n in names]
    f1 = [lr["per_class_report"][n]["f1-score"] for n in names]

    b1 = ax1.bar(x - w, prec, w, label="Precision (정밀도)", color="#3498DB")
    b2 = ax1.bar(x, rec, w, label="Recall (재현율)", color="#2ECC71")
    b3 = ax1.bar(x + w, f1, w, label="F1-Score", color="#9B59B6")
    ax1.set_ylim(0.0, 1.12)
    ax1.set_xticks(x)
    ax1.set_xticklabels([n.split(".")[-1] for n in names], fontsize=10, fontweight="bold")
    ax1.set_ylabel("점수 (0.0 ~ 1.0)", fontsize=10.5, fontweight="bold")
    ax1.set_title("카테고리별 상세 성능 (Logistic Regression)", fontsize=11, fontweight="bold")
    ax1.grid(axis="y", linestyle="--", alpha=0.4)
    ax1.legend(loc="lower right", fontsize=9)
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.2f}",
                     ha="center", va="bottom", fontsize=8, fontweight="bold")

    # Right: Model comparison (LR vs LinearSVC)
    metrics = ["Accuracy", "Macro-F1", "Weighted-F1"]
    lr_vals = [lr["accuracy"], lr["macro_f1"], lr["weighted_f1"]]
    svm_vals = [svm["accuracy"], svm["macro_f1"], svm["weighted_f1"]]
    xm = np.arange(len(metrics))
    wm = 0.32
    m1 = ax2.bar(xm - wm / 2, lr_vals, wm, label="Logistic Regression", color="#2980B9")
    m2 = ax2.bar(xm + wm / 2, svm_vals, wm, label="Linear SVM (LinearSVC)", color="#E67E22")
    ax2.set_ylim(0.0, 1.12)
    ax2.set_xticks(xm)
    ax2.set_xticklabels(metrics, fontsize=10, fontweight="bold")
    ax2.set_ylabel("점수 (0.0 ~ 1.0)", fontsize=10.5, fontweight="bold")
    ax2.set_title("선형 분류 모델 성능 비교 (LR vs LinearSVC)", fontsize=11, fontweight="bold")
    ax2.grid(axis="y", linestyle="--", alpha=0.4)
    ax2.legend(loc="lower right", fontsize=9)
    for bars in (m1, m2):
        for bar in bars:
            h = bar.get_height()
            ax2.text(bar.get_x() + bar.get_width() / 2, h + 0.015, f"{h:.4f}",
                     ha="center", va="bottom", fontsize=8.5, fontweight="bold")

    fig.tight_layout()
    fig.savefig(DIAGRAMS_DIR / "06_classification_metrics.png", bbox_inches="tight", facecolor="white")
    plt.close(fig)


def main() -> int:
    _setup_korean_font()
    DIAGRAMS_DIR.mkdir(parents=True, exist_ok=True)
    results = _load_results()

    generate_01_system_architecture()
    generate_02_tfidf_math_pipeline()
    generate_03_cosine_similarity_geometry()
    generate_04_confusion_matrix(results)
    generate_05_bow_limitation_comparison()
    generate_06_classification_metrics(results)

    print(f"Generated 6 high-resolution diagrams in {DIAGRAMS_DIR}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
