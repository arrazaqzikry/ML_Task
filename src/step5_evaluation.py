"""
Task 3: Cost-Sensitive Evaluation Metrics (Weighted Accuracy, Spam Precision,
Spam Recall, and Total Cost Ratio) with micro-averaging across 10 folds.

Run from the project root:
    python3.12 src/step5_evaluation.py
"""
import numpy as np
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from step1_load_corpus import load_version_corpus, resolve_corpus_root
from step2_vectorize import build_corpus_tf_matrix
from step3_mi_selection import compute_binary_mi_for_fold, get_fold_top_n_matrices
from step4_naive_bayes import (
    LAMBDAS,
    banner,
    section,
    table,
    to_binary_labels,
    learn_naive_bayes_text,
    log_odds,
    confusion_counts,
)


# ---------------------------------------------------------------------------
# Cost-Sensitive Evaluation Metrics (Task 3)
# ---------------------------------------------------------------------------
def compute_metrics(tp: int, tn: int, fp: int, fn: int, lam: float) -> dict:
    """
    Compute W_acc, Spam Precision (P), Spam Recall (R), and Total Cost Ratio (TCR_lambda).
    Spam is the positive class (1); Ham is the negative class (0).

    Edge cases handled:
      - TP + FP == 0 (e.g., conservative lambda=99): Precision is None (N/A)
      - FP == 0 and FN == 0: TCR is float('inf')
    """
    # 1. Weighted Accuracy
    w_denom = lam * (tn + fp) + (tp + fn)
    w_acc = (lam * tn + tp) / w_denom if w_denom > 0 else float("nan")

    # 2. Spam Precision & Spam Recall
    precision = tp / (tp + fp) if (tp + fp) > 0 else None
    recall = tp / (tp + fn) if (tp + fn) > 0 else None

    # 3. Total Cost Ratio (TCR_lambda)
    tcr_denom = lam * fp + fn
    tcr = float("inf") if tcr_denom == 0 else (tp + fn) / tcr_denom

    return {
        "lambda": lam,
        "TP": int(tp),
        "TN": int(tn),
        "FP": int(fp),
        "FN": int(fn),
        "W_acc": w_acc,
        "Precision": precision,
        "Recall": recall,
        "TCR": tcr,
    }


def format_metric(val, decimals: int = 4) -> str:
    """Format metric value safely, displaying None as 'N/A' and infinity as 'inf'."""
    if val is None:
        return "N/A"
    if np.isinf(val):
        return "inf"
    return f"{val:.{decimals}f}"


def evaluate_10fold_cv(
        tf_matrix,
        labels,
        folds,
        ranked_per_fold: dict,
        top_n: int | None,
        lambdas=LAMBDAS,
) -> dict:
    """
    Evaluate 10-fold CV for a given top_n vocabulary size using micro-averaging:
    sums (TP, TN, FP, FN) across all 10 test folds before computing metrics.
    """
    totals = {lam: np.zeros(4, dtype=int) for lam in lambdas}

    for test_fold in range(1, 11):
        X_train, y_train, X_test, y_test = get_fold_top_n_matrices(
            tf_matrix, labels, folds, test_fold, ranked_per_fold[test_fold], top_n=top_n
        )
        model = learn_naive_bayes_text(X_train, y_train)
        lo = log_odds(model, X_test)
        y_true = to_binary_labels(y_test)

        for lam in lambdas:
            y_pred = (lo > np.log(lam)).astype(int)
            totals[lam] += confusion_counts(y_true, y_pred)

    return {
        lam: compute_metrics(*totals[lam], lam=lam)
        for lam in lambdas
    }


def no_filter_baseline(labels, lambdas=LAMBDAS) -> dict:
    """
    No-Filter baseline where every email goes to the inbox (TP=0, FP=0).
    Used in Experiment 4 to compare against cost-sensitive thresholds.
    """
    y_bin = to_binary_labels(labels)
    n_spam = int((y_bin == 1).sum())
    n_ham = int((y_bin == 0).sum())
    return {
        lam: compute_metrics(tp=0, tn=n_ham, fp=0, fn=n_spam, lam=lam)
        for lam in lambdas
    }


def print_metrics_table(results: dict, title: str):
    """Print an aligned summary table using Task 2's table helper."""
    section(title)
    headers = ["lambda", "TP", "TN", "FP", "FN", "W_acc", "Precision", "Recall", "TCR"]
    rows = [
        [
            lam,
            m["TP"],
            m["TN"],
            m["FP"],
            m["FN"],
            format_metric(m["W_acc"], 4),
            format_metric(m["Precision"], 4),
            format_metric(m["Recall"], 4),
            format_metric(m["TCR"], 2),
        ]
        for lam, m in results.items()
    ]
    table(headers, rows, aligns=[">"] * 9)


# ---------------------------------------------------------------------------
# Sanity check run (lemm_stop, N = 100)
# ---------------------------------------------------------------------------
def main():
    version, N = "lemm_stop", 100
    banner(f"TASK 3  Cost-Sensitive Evaluation  |  corpus = {version}  |  N = {N}")

    project_root = Path(__file__).resolve().parent.parent
    corpus_root = resolve_corpus_root(project_root)
    records = load_version_corpus(corpus_root / version, version)
    _, _, tf_matrix, labels, folds, _ = build_corpus_tf_matrix(records)

    # Precompute fold-isolated MI rankings once across all 10 folds
    ranked_per_fold = {
        fold: compute_binary_mi_for_fold(tf_matrix, labels, folds, fold)[1]
        for fold in range(1, 11)
    }

    results = evaluate_10fold_cv(tf_matrix, labels, folds, ranked_per_fold, top_n=N)
    print_metrics_table(results, f"10-Fold Micro-Averaged Metrics ({version}, N={N})")

    baseline = no_filter_baseline(labels)
    print_metrics_table(baseline, "No-Filter Baseline (TP=0, FP=0)")
    print("=" * 78)


if __name__ == "__main__":
    main()