from collections import Counter
from pathlib import Path
import sys
# Let `python src\stepN.py` work too: put the project folder on the import path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import re
import numpy as np

from src.step1_load_corpus import load_version_corpus, resolve_corpus_root

TOKEN_PATTERN = re.compile(r"[a-z0-9_']+")


def split_subject_and_body(raw_text: str) -> tuple[str, str]:
    """
    Split an email into (subject_text, body_text).
    Ling-Spam files typically begin with 'Subject: ...' on the first non-empty line.
    """
    lines = raw_text.splitlines()
    subject = ""
    body_start_idx = 0

    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped:
            continue
        if stripped.lower().startswith("subject:"):
            subject = stripped[len("subject:") :].strip()
            body_start_idx = idx + 1
        break

    body = "\n".join(lines[body_start_idx:])
    return subject, body

def tokenize_email(raw_text: str) -> dict[str, list[str]]:
    """Extract subject tokens, body tokens, and combined tokens for one email."""
    subject_text, body_text = split_subject_and_body(raw_text)
    subject_tokens = TOKEN_PATTERN.findall(subject_text.lower())
    body_tokens = TOKEN_PATTERN.findall(body_text.lower())
    return {
        "subject_tokens": subject_tokens,
        "body_tokens": body_tokens,
        "all_tokens": subject_tokens + body_tokens,
    }


def build_corpus_tf_matrix(
    records: list[dict],
) -> tuple[list[str], dict[str, int], np.ndarray, np.ndarray, np.ndarray, list[dict[str, list[str]]]]:
    """
    Parse and tokenize all emails once into memory, then build:
      - vocab: sorted list of unique tokens across the corpus
      - word_to_col: mapping token -> column index in [0, V-1]
      - tf_matrix: int32 array of shape (num_docs, V) where tf_matrix[d, w] = count(w in d)
      - labels: int64 array of shape (num_docs,) where 1 = Spam, 0 = Ham
      - folds: int64 array of shape (num_docs,) with fold IDs 1..10
      - parsed_docs: list of token dictionaries per email for inspection/reuse
    """
    parsed_docs: list[dict[str, list[str]]] = []
    doc_counters: list[Counter[str]] = []
    vocab_set: set[str] = set()

    for rec in records:
        tokens_info = tokenize_email(rec["text"])
        parsed_docs.append(tokens_info)
        counts = Counter(tokens_info["all_tokens"])
        doc_counters.append(counts)
        vocab_set.update(counts.keys())

    vocab = sorted(vocab_set)
    word_to_col = {word: col_idx for col_idx, word in enumerate(vocab)}

    num_docs = len(records)
    num_words = len(vocab)
    tf_matrix = np.zeros((num_docs, num_words), dtype=np.int32)
    labels = np.zeros(num_docs, dtype=np.int64)
    folds = np.zeros(num_docs, dtype=np.int64)

    for doc_idx, (rec, counts) in enumerate(zip(records, doc_counters)):
        labels[doc_idx] = 1 if rec["label"] == "Spam" else 0
        folds[doc_idx] = rec["fold"]
        for word, freq in counts.items():
            tf_matrix[doc_idx, word_to_col[word]] = freq

    return vocab, word_to_col, tf_matrix, labels, folds, parsed_docs


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    corpus_root = resolve_corpus_root(project_root)

    version = "lemm_stop"
    records = load_version_corpus(corpus_root / version, version)
    vocab, _, tf_matrix, labels, folds, parsed_docs = build_corpus_tf_matrix(records)

    print(f"Version: {version}")
    print(f"TF matrix shape (docs x vocab): {tf_matrix.shape}")
    print(f"Total token occurrences in matrix: {int(tf_matrix.sum())}")
    print(f"Sample doc 0 subject tokens: {parsed_docs[0]['subject_tokens'][:8]}")
    print(f"Sample doc 0 body tokens count: {len(parsed_docs[0]['body_tokens'])}")
    print(f"Doc 0 fold={folds[0]}, label={'Spam' if labels[0] == 1 else 'Ham'}")


if __name__ == "__main__":
    main()