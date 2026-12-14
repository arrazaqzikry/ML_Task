"""
Task 2: Multinomial Naive Bayes from scratch (Mitchell, Machine Learning, p.183),
with log-space inference and a cost-sensitive threshold lambda.

Input: the top-N matrices from step3_mi_selection.py
    X_train (n_train, N), y_train (n_train,), X_test (n_test, N)

Run from the project root:
    python src/step4_naive_bayes.py
"""
import numpy as np
import sys
from pathlib import Path
# Let `python src\stepN.py` work too: put the project folder on the import path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

HAM, SPAM = 0, 1
LAMBDAS = (1, 9, 99)


# ---------------------------------------------------------------------------
# Classifier
# ---------------------------------------------------------------------------
def to_binary_labels(y):
    """Accepts 'Spam'/'Ham' strings, booleans or 0/1 ints -> 1 = Spam, 0 = Ham."""
    y = np.asarray(y)
    if y.dtype.kind in ("U", "S", "O"):
        return (np.char.lower(y.astype(str)) == "spam").astype(int)
    return y.astype(int)


def learn_naive_bayes_text(X_train, y_train):
    """
    LEARN_NAIVE_BAYES_TEXT(Examples, V)
      P(v_j)       = |docs_j| / |Examples|
      P(w_k | v_j) = (n_k + 1) / (n + |Vocabulary|)        (Laplace, alpha = 1)
    n_k = count of w_k in all class-j training emails
    n   = total word positions in class-j emails (over the N selected words)
    """
    X = np.asarray(X_train, dtype=np.float64)
    y = to_binary_labels(y_train)
    N = X.shape[1]                                  # |Vocabulary| = N

    log_prior = np.zeros(2)
    log_lik = np.zeros((2, N))
    n_docs = np.zeros(2, dtype=int)
    n_words = np.zeros(2, dtype=int)
    for v in (HAM, SPAM):
        docs_v = X[y == v]
        n_docs[v] = len(docs_v)
        log_prior[v] = np.log(len(docs_v) / len(X))
        n_k = docs_v.sum(axis=0)
        n = n_k.sum()
        n_words[v] = int(n)
        log_lik[v] = np.log((n_k + 1.0) / (n + N))
    return {"log_prior": log_prior, "log_lik": log_lik,
            "n_docs": n_docs, "n_words": n_words, "N": N}


def log_scores(model, X_test):
    """
    log S(v_j) = log P(v_j) + sum_w count(w, Email) * log P(w | v_j)
    Returns an (n_test, 2) array: column 0 = Ham, column 1 = Spam.
    One matrix multiply, no products of small probabilities, so no underflow.
    """
    X = np.asarray(X_test, dtype=np.float64)
    return X @ model["log_lik"].T + model["log_prior"]


def log_odds(model, X_test):
    """log S(Spam) - log S(Ham)  ( = ln[P(Spam|Email) / P(Ham|Email)] )."""
    s = log_scores(model, X_test)
    return s[:, SPAM] - s[:, HAM]


def classify_naive_bayes_text(model, X_test, lam=1.0):
    """CLASSIFY_NAIVE_BAYES_TEXT with cost rule:
       Spam iff log S(Spam) - log S(Ham) > ln(lambda)."""
    return (log_odds(model, X_test) > np.log(lam)).astype(int)


def confusion_counts(y_true, y_pred):
    """Return (TP, TN, FP, FN) with Spam as the positive class."""
    tp = int(((y_pred == SPAM) & (y_true == SPAM)).sum())
    tn = int(((y_pred == HAM) & (y_true == HAM)).sum())
    fp = int(((y_pred == SPAM) & (y_true == HAM)).sum())
    fn = int(((y_pred == HAM) & (y_true == SPAM)).sum())
    return tp, tn, fp, fn


# ---------------------------------------------------------------------------
# Pretty printing helpers
# ---------------------------------------------------------------------------
WIDTH = 78


def banner(title):
    print("\n" + "=" * WIDTH)
    print(f" {title}")
    print("=" * WIDTH)


def section(title):
    print(f"\n--- {title} " + "-" * max(0, WIDTH - len(title) - 5))


def table(headers, rows, aligns=None):
    """Print a simple aligned text table."""
    cols = list(zip(*([headers] + [[str(c) for c in r] for r in rows])))
    widths = [max(len(str(c)) for c in col) for col in cols]
    aligns = aligns or ["<"] + [">"] * (len(headers) - 1)

    def fmt(row):
        return "  ".join(f"{str(c):{a}{w}}" for c, a, w in zip(row, aligns, widths))

    print("  " + fmt(headers))
    print("  " + "  ".join("-" * w for w in widths))
    for r in rows:
        print("  " + fmt(r))


def label_name(v):
    return "Spam" if v == SPAM else "Ham"


# ---------------------------------------------------------------------------
# Demo run: every step printed
# ---------------------------------------------------------------------------
def main():
    from pathlib import Path
    from src.step1_load_corpus import load_version_corpus, resolve_corpus_root
    from src.step2_vectorize import build_corpus_tf_matrix
    from src.step3_mi_selection import compute_binary_mi_for_fold, get_fold_top_n_matrices

    version, N, demo_fold, n_show = "lemm_stop", 100, 1, 10

    banner(f"TASK 2  Multinomial Naive Bayes  |  corpus = {version}  |  N = {N}")

    # ---- Task 1 pipeline (run silently; its output is in steps 1-3) --------
    project_root = Path(__file__).resolve().parent.parent
    corpus_root = resolve_corpus_root(project_root)
    records = load_version_corpus(corpus_root / version, version)
    n_spam_all = sum(r["label"] == "Spam" for r in records)
    vocab, _, tf_matrix, labels, folds, _ = build_corpus_tf_matrix(records)

    # ---- Detailed walkthrough on one fold -----------------------------------
    print(f" Walkthrough on test fold {demo_fold} (trained on the other 9 folds)")
    _, ranked = compute_binary_mi_for_fold(tf_matrix, labels, folds, demo_fold)
    X_train, y_train, X_test, y_test = get_fold_top_n_matrices(
        tf_matrix, labels, folds, demo_fold, ranked, top_n=N)
    y_train, y_true = to_binary_labels(y_train), to_binary_labels(y_test)
    selected_words = [vocab[c] for c in ranked[:N]]
    print(f"  Input from Task 1: X_train {X_train.shape}, X_test {X_test.shape}")

    # Step 1: learn
    section("Step 1  learn_naive_bayes_text  (priors + Laplace likelihoods)")
    model = learn_naive_bayes_text(X_train, y_train)
    print("  Class priors  P(v) = |docs_v| / |Examples|")
    table(["Class", "Docs", "P(v)", "log P(v)", "n (word positions)"],
          [[label_name(v), model["n_docs"][v], f"{np.exp(model['log_prior'][v]):.4f}",
            f"{model['log_prior'][v]:.4f}", f"{model['n_words'][v]:,}"] for v in (HAM, SPAM)])
    print(f"\n  Likelihoods  P(w|v) = (n_k + 1) / (n + {N})")
    p = np.exp(model["log_lik"])
    ratio = p[SPAM] / p[HAM]
    for title, idx, r, r_name in (
            ("Most Spam-indicative words", np.argsort(-ratio)[:n_show], ratio, "Spam/Ham"),
            ("Most Ham-indicative words", np.argsort(ratio)[:n_show], 1 / ratio, "Ham/Spam")):
        print(f"\n  {title}:")
        table(["Word", "P(w|Spam)", "P(w|Ham)", r_name],
              [[selected_words[k], f"{p[SPAM][k]:.5f}", f"{p[HAM][k]:.5f}", f"{r[k]:.2f}"]
               for k in idx])

    # Step 2: log-space scores
    section("Step 2  log_scores / log_odds  (log space, no underflow)")
    scores = log_scores(model, X_test)
    lo = scores[:, SPAM] - scores[:, HAM]
    test_idx = np.where(folds == demo_fold)[0]
    half = n_show // 2
    sample = np.concatenate([np.where(y_true == HAM)[0][:half],
                             np.where(y_true == SPAM)[0][:half]])
    print(f"  Sample test emails ({half} Ham + {half} Spam):")
    table(["File", "True", "log S(Spam)", "log S(Ham)", "log-odds"],
          [[records[test_idx[i]]["filename"], label_name(y_true[i]),
            f"{scores[i, SPAM]:.2f}", f"{scores[i, HAM]:.2f}", f"{lo[i]:+.2f}"]
           for i in sample],
          ["<", "<", ">", ">", ">"])

    # Step 3: threshold
    section("Step 3  Cost-sensitive decision  Spam iff log-odds > ln(lambda)")
    preds = {lam: (lo > np.log(lam)).astype(int) for lam in LAMBDAS}
    print(f"  Predictions for the same {len(sample)} emails:")
    table(["File", "True"] + [f"lambda={lam}" for lam in LAMBDAS],
          [[records[test_idx[i]]["filename"], label_name(y_true[i])]
           + [label_name(preds[lam][i]) for lam in LAMBDAS] for i in sample],
          ["<", "<", ">", ">", ">"])
    print(f"\n  Confusion counts for fold {demo_fold} ({len(y_true)} test emails):")
    table(["lambda", "ln(lambda)", "TP", "TN", "FP", "FN"],
          [[lam, f"{np.log(lam):.2f}", *confusion_counts(y_true, preds[lam])] for lam in LAMBDAS],
          [">"] * 6)

    # ---- All 10 folds -------------------------------------------------------
    banner("10-FOLD CROSS-VALIDATION  |  same steps 1-3 for every fold")
    totals = {lam: np.zeros(4, dtype=int) for lam in LAMBDAS}
    rows = []
    for test_fold in range(1, 11):
        _, ranked_f = compute_binary_mi_for_fold(tf_matrix, labels, folds, test_fold)
        Xtr, ytr, Xte, yte = get_fold_top_n_matrices(
            tf_matrix, labels, folds, test_fold, ranked_f, top_n=N)
        m = learn_naive_bayes_text(Xtr, ytr)
        lo_f = log_odds(m, Xte)
        yt = to_binary_labels(yte)
        row = [test_fold, len(yt), int(yt.sum())]
        for lam in LAMBDAS:
            c = confusion_counts(yt, (lo_f > np.log(lam)).astype(int))
            totals[lam] += c
            row.append(f"{c[2]} / {c[3]}")
        rows.append(row)
    table(["Fold", "Test", "Spam"] + [f"FP/FN l={lam}" for lam in LAMBDAS], rows, [">"] * 6)

    section("Totals over all 10 folds (input for Task 3 metrics)")
    table(["lambda", "TP", "TN", "FP", "FN", "Errors"],
          [[lam, *totals[lam], int(totals[lam][2] + totals[lam][3])] for lam in LAMBDAS],
          [">"] * 6)
    tp, tn, fp, fn = totals[1]
    print(f"\n  Check: TP+FN = {tp + fn} spam, TN+FP = {tn + fp} ham "
          f"(corpus has {n_spam_all} spam, {len(records) - n_spam_all} ham)")
    print("=" * WIDTH)


if __name__ == "__main__":
    main()
