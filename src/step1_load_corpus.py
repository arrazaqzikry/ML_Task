from collections import Counter
from pathlib import Path


def resolve_corpus_root(project_root: Path) -> Path:
    """Locate the extracted Ling-Spam root folder containing bare, lemm, lemm_stop, and stop."""
    expected_versions = {"bare", "lemm", "lemm_stop", "stop"}
    candidates = [
        project_root / "data" / "lingspam_public",
        project_root / "data",
        project_root / "lingspam_public",
    ]
    for candidate in candidates:
        if candidate.exists() and expected_versions.issubset(
            {p.name for p in candidate.iterdir() if p.is_dir()}
        ):
            return candidate
    raise FileNotFoundError(
        "Could not find 'bare', 'lemm', 'lemm_stop', and 'stop' inside 'data/lingspam_public'."
    )


def load_version_corpus(version_dir: Path, version_name: str) -> list[dict]:
    """
    Load all emails from part1..part10 for a single corpus version.

    Each record stores:
      - doc_id: relative identifier like 'lemm_stop/part1/spmsg1.txt'
      - version: 'bare', 'lemm', 'lemm_stop', or 'stop'
      - fold: integer 1..10
      - filename: .txt filename
      - label: 'Spam' if filename starts with 'spmsg', else 'Ham'
      - text: full text read from the file
    """
    if not version_dir.exists():
        raise FileNotFoundError(f"Version folder missing: {version_dir}")

    records: list[dict] = []
    for fold_num in range(1, 11):
        part_dir = version_dir / f"part{fold_num}"
        if not part_dir.exists():
            raise FileNotFoundError(f"Missing fold directory: {part_dir}")

        for file_path in sorted(part_dir.glob("*.txt"), key=lambda p: p.name):
            label = "Spam" if file_path.name.startswith("spmsg") else "Ham"
            text = file_path.read_text(encoding="latin-1")
            records.append(
                {
                    "doc_id": f"{version_name}/part{fold_num}/{file_path.name}",
                    "version": version_name,
                    "fold": fold_num,
                    "filename": file_path.name,
                    "label": label,
                    "text": text,
                }
            )
    return records


def summarize_records(records: list[dict]) -> None:
    """Print total message count, Spam/Ham counts, and message counts per fold."""
    label_counts = Counter(item["label"] for item in records)
    fold_counts = Counter(item["fold"] for item in records)
    print(f"Total messages: {len(records)} | Labels: {dict(label_counts)}")
    print("Per-fold counts (part1..part10):", [fold_counts[f] for f in range(1, 11)])


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    corpus_root = resolve_corpus_root(project_root)
    print(f"Using corpus root: {corpus_root}\n")

    for ver in ["bare", "lemm", "lemm_stop", "stop"]:
        ver_records = load_version_corpus(corpus_root / ver, ver)
        print(f"=== {ver} ===")
        summarize_records(ver_records)
        print()


if __name__ == "__main__":
    main()