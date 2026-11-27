"""Consolidate pure production source files into NOTEBOOKLM_FULL_SOURCE.txt."""

from pathlib import Path


PROJECT_ROOT = Path(__file__).resolve().parent.parent
OUTPUT_PATH = PROJECT_ROOT / "NOTEBOOKLM_FULL_SOURCE.txt"

PRODUCTION_FILES = [
    "src/config.py",
    "src/data_loader.py",
    "src/preprocessor.py",
    "src/tfidf.py",
    "src/search_engine.py",
    "src/classifier.py",
    "main.py",
]


def build_notebooklm_source() -> Path:
    """Concatenate only production Python source files with clear file headers."""
    sections = [
        "=" * 80,
        "PROJECT: NumPy TF-IDF Document Search & Classification System (codyssey-a4-01)",
        "CONTENTS: Pure Production Source Code Only (2-Tier Commented)",
        "FILES INCLUDED: " + ", ".join(PRODUCTION_FILES),
        "=" * 80,
        "",
    ]

    for rel_path in PRODUCTION_FILES:
        file_path = PROJECT_ROOT / rel_path
        if not file_path.exists():
            raise FileNotFoundError(f"Missing production source file: {rel_path}")
        code = file_path.read_text(encoding="utf-8")
        sections.extend(
            [
                "#" * 80,
                f"# FILE: {rel_path}",
                "#" * 80,
                code.rstrip(),
                "",
                "",
            ]
        )

    OUTPUT_PATH.write_text("\n".join(sections), encoding="utf-8")
    return OUTPUT_PATH


if __name__ == "__main__":
    out = build_notebooklm_source()
    print(f"Built {out} ({out.stat().st_size:,} bytes) from {len(PRODUCTION_FILES)} production files.")
