from pathlib import Path
import sys
# Let `python src\stepN.py` work too: put the project folder on the import path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import numpy as np

from src.step1_load_corpus import load_version_corpus, resolve_corpus_root
from src.step2_vectorize import build_corpus_tf_matrix


def compute_binary_mi_for_fold(
    tf_matrix: np.ndarray,
    labels: np.ndarray,
    folds: np.ndarray,
    test_fold: int,
) -> tuple[np.ndarray, np.ndarray]:
    """
    Compute Binary Mutual Information MI(X; C) strictly on the 9 training folds
    (folds != test_fold).

    Returns:
      - mi_scores: float64 array of shape (V,)
      - ranked_indices: int64 array of column indices sorted by MI descending
    """
    train_mask = folds != test_fold
    tf_train = tf_matrix[train_mask]
    y_train = labels[train_mask]

    n_total = len(y_train)
    spam_mask = y_train == 1
    ham_mask = y_train == 0

    n_spam = int(np.sum(spam_mask))
    n_ham = int(np.sum(ham_mask))

    if n_total == 0 or n_spam == 0 or n_ham == 0:
        raise ValueError(
            f"Invalid training set for test_fold={test_fold}: "
            f"total={n_total}, spam={n_spam}, ham={n_ham}"
        )

    # X = 1 if word occurs at least once in email, else 0
    present_train = (tf_train > 0).astype(np.int64)

    c_11 = np.sum(present_train[spam_mask], axis=0)  # X=1, C=Spam
    c_10 = np.sum(present_train[ham_mask], axis=0)   # X=1, C=Ham
    c_01 = n_spam - c_11                              # X=0, C=Spam
    c_00 = n_ham - c_10                               # X=0, C=Ham

    n_x1 = c_11 + c_10
    n_x0 = c_01 + c_00

    p_c1 = n_spam / n_total
    p_c0 = n_ham / n_total
    p_x1 = n_x1 / n_total
    p_x0 = n_x0 / n_total

    mi_scores = np.zeros(tf_matrix.shape[1], dtype=np.float64)

    # Four joint states: (joint_count, P(X=x), P(C=c))
    joint_terms = [
        (c_11, p_x1, p_c1),
        (c_10, p_x1, p_c0),
        (c_01, p_x0, p_c1),
        (c_00, p_x0, p_c0),
    ]

    for count_xc, p_x, p_c in joint_terms:
        # Skip zero counts where P(X=x, C=c) = 0 since 0 * log2(0) = 0
        valid = (count_xc > 0) & (p_x > 0.0) & (p_c > 0.0)
        if not np.any(valid):
            continue

        p_xc = np.zeros_like(mi_scores)
        p_xc[valid] = count_xc[valid] / n_total

        denom = np.ones_like(mi_scores)
        denom[valid] = p_x[valid] * p_c

        ratio = np.ones_like(mi_scores)
        ratio[valid] = p_xc[valid] / denom[valid]

        mi_scores[valid] += p_xc[valid] * np.log2(ratio[valid])

    ranked_indices = np.argsort(-mi_scores, kind="mergesort")
    return mi_scores, ranked_indices


def rank_all_folds(
    tf_matrix: np.ndarray,
    labels: np.ndarray,
    folds: np.ndarray,
) -> dict[int, dict[str, np.ndarray]]:
    """Compute MI rankings once per fold for test_fold = 1..10."""
    rankings: dict[int, dict[str, np.ndarray]] = {}
    for test_fold in range(1, 11):
        scores, ranked_idx = compute_binary_mi_for_fold(tf_matrix, labels, folds, test_fold)
        rankings[test_fold] = {
            "mi_scores": scores,
            "ranked_indices": ranked_idx,
        }
    return rankings


def get_fold_top_n_matrices(
    tf_matrix: np.ndarray,
    labels: np.ndarray,
    folds: np.ndarray,
    test_fold: int,
    ranked_indices: np.ndarray,
    top_n: int | None,
) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Return (X_train, y_train, X_test, y_test) sliced to the top N MI words."""
    if top_n is None or top_n >= len(ranked_indices):
        selected_cols = ranked_indices
    else:
        selected_cols = ranked_indices[:top_n]

    train_mask = folds != test_fold
    test_mask = folds == test_fold

    x_train = tf_matrix[train_mask][:, selected_cols]
    y_train = labels[train_mask]
    x_test = tf_matrix[test_mask][:, selected_cols]
    y_test = labels[test_mask]
    return x_train, y_train, x_test, y_test


def main() -> None:
    project_root = Path(__file__).resolve().parent.parent
    corpus_root = resolve_corpus_root(project_root)

    version = "lemm_stop"
    records = load_version_corpus(corpus_root / version, version)
    vocab, _, tf_matrix, labels, folds, _ = build_corpus_tf_matrix(records)

    fold_rankings = rank_all_folds(tf_matrix, labels, folds)
    print(f"MI ranking complete for '{version}' across 10 folds.\n")

    for fold_num in [1, 5, 10]:
        scores = fold_rankings[fold_num]["mi_scores"]
        ranked_idx = fold_rankings[fold_num]["ranked_indices"]
        top_words = [(vocab[i], round(float(scores[i]), 5)) for i in ranked_idx[:5]]
        print(f"Fold {fold_num} top 5 MI words: {top_words}")

    x_tr, y_tr, x_te, y_te = get_fold_top_n_matrices(
        tf_matrix,
        labels,
        folds,
        test_fold=1,
        ranked_indices=fold_rankings[1]["ranked_indices"],
        top_n=100,
    )
    print(
        f"\nFold 1 (N=100) -> X_train: {x_tr.shape}, y_train: {y_tr.shape}, "
        f"X_test: {x_te.shape}, y_test: {y_te.shape}"
    )


if __name__ == "__main__":
    main()