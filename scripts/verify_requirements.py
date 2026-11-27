"""Evaluator one-click requirement verification runner with terminal table and JSON output."""

import json
import re
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List


PROJECT_ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(PROJECT_ROOT))

from main import run_full_experiment, search
from src.config import ARTIFACTS_DIR, DEFAULT_CONFIG, DIAGRAMS_DIR


def _configure_utf8_stdout() -> None:
    if hasattr(sys.stdout, "reconfigure"):
        sys.stdout.reconfigure(encoding="utf-8", errors="replace")


def check_markdown_relative_image_paths() -> Dict[str, Any]:
    """Verify no markdown file uses broken local absolute file:/// paths for images."""
    bad_refs: List[str] = []
    md_files = list(PROJECT_ROOT.glob("*.md")) + list((PROJECT_ROOT / "study").glob("*.md"))
    pattern = re.compile(r"!\[[^\]]*\]\((file:///|[A-Za-z]:[\\/])")
    for md in md_files:
        content = md.read_text(encoding="utf-8", errors="ignore")
        if pattern.search(content):
            bad_refs.append(str(md.relative_to(PROJECT_ROOT)))
    return {"passed": len(bad_refs) == 0, "files_with_abs_paths": bad_refs}


def run_unit_tests() -> Dict[str, Any]:
    """Run unittest suite and capture pass status and duration."""
    t0 = time.perf_counter()
    proc = subprocess.run(
        [sys.executable, "-m", "unittest", "discover", "-s", "tests"],
        cwd=str(PROJECT_ROOT),
        capture_output=True,
        text=True,
    )
    elapsed = round(time.perf_counter() - t0, 3)
    return {
        "passed": proc.returncode == 0,
        "elapsed_sec": elapsed,
        "summary_line": (proc.stderr.strip().splitlines()[-1] if proc.stderr.strip() else ""),
    }


def main() -> int:
    _configure_utf8_stdout()
    results_path = ARTIFACTS_DIR / "experiment_results.json"
    if results_path.exists():
        summary = json.loads(results_path.read_text(encoding="utf-8"))
    else:
        summary = run_full_experiment(DEFAULT_CONFIG, save_json=True)

    ds = summary["dataset"]
    ver = summary["tfidf_verification"]
    lr = summary["classification"]["logistic_regression"]
    svm = summary["classification"]["linear_svm"]
    unit = run_unit_tests()
    img_path_check = check_markdown_relative_image_paths()

    sample_search = search("NASA space shuttle orbit", top_k=5)
    diagrams = sorted(p.name for p in DIAGRAMS_DIR.glob("*.png")) if DIAGRAMS_DIR.exists() else []

    checks = [
        {
            "id": "REQ-1",
            "item": "데이터셋 규모 (>= 500문서, >= 2카테고리)",
            "passed": ds["total_docs"] >= 500 and len(ds["categories"]) >= 2,
            "detail": f"{ds['total_docs']} docs, {len(ds['categories'])} categories",
        },
        {
            "id": "REQ-2",
            "item": "NumPy TF-IDF vs Sklearn 오차 (< 1e-6)",
            "passed": bool(ver["passed"]),
            "detail": f"max_abs_diff={ver['max_abs_diff']:.3e}, vocab_match={ver['vocab_match']}",
        },
        {
            "id": "REQ-3",
            "item": "코사인 유사도 Top-5 검색 API 동작",
            "passed": len(sample_search) == 5 and all(len(r) == 3 for r in sample_search),
            "detail": f"top1_score={sample_search[0][0]:.4f}, doc_id={sample_search[0][1]}" if sample_search else "empty",
        },
        {
            "id": "REQ-4",
            "item": "분류 성능(LR/SVM) 및 오분류 >= 5건 수집",
            "passed": lr["accuracy"] > 0.7 and len(lr["misclassified_samples"]) >= 5,
            "detail": f"LR Acc={lr['accuracy']:.4f} / SVM Acc={svm['accuracy']:.4f} / misclf={len(lr['misclassified_samples'])}",
        },
        {
            "id": "REQ-5",
            "item": "초고속 단위 테스트 100% 통과",
            "passed": unit["passed"],
            "detail": f"{unit['summary_line']} ({unit['elapsed_sec']}s)",
        },
        {
            "id": "REQ-6",
            "item": "Matplotlib 다이어그램 생성 & 상대경로 준수",
            "passed": len(diagrams) >= 4 and img_path_check["passed"],
            "detail": f"{len(diagrams)} PNGs, abs_path_violations={len(img_path_check['files_with_abs_paths'])}",
        },
    ]

    all_passed = all(c["passed"] for c in checks)

    print("=" * 84)
    print("  CODYSSEY A4-01 EVALUATOR REQUIREMENT VERIFICATION REPORT")
    print("=" * 84)
    print(f"{'ID':<7} | {'STATUS':<6} | {'REQUIREMENT':<36} | DETAIL")
    print("-" * 84)
    for c in checks:
        status = "PASS" if c["passed"] else "FAIL"
        print(f"{c['id']:<7} | {status:<6} | {c['item']:<36} | {c['detail']}")
    print("-" * 84)
    print(f"OVERALL VERDICT: {'ALL CHECKS PASSED' if all_passed else 'SOME CHECKS FAILED'}")
    print("=" * 84)

    json_payload = {
        "overall_passed": all_passed,
        "checks": checks,
        "sample_search_top3": [
            {"score": s, "doc_id": d, "snippet": snip[:80]}
            for s, d, snip in sample_search[:3]
        ],
    }
    print("\n[JSON VERIFICATION PAYLOAD]")
    print(json.dumps(json_payload, indent=2, ensure_ascii=False))
    return 0 if all_passed else 1


if __name__ == "__main__":
    raise SystemExit(main())
