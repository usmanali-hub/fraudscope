"""Imbalance-aware metrics, implemented directly (no sklearn).

PR-AUC here is average precision (step-wise area under the precision-recall
curve): sum over thresholds of (recall gain) * precision. Its floor for a
useless ranker is the prevalence, not 0.5, which is why it is the headline
metric at a ~1-2% fraud rate while ROC-AUC flatters every model.
"""

from __future__ import annotations

import numpy as np


def _check(y, scores):
    y = np.asarray(y, dtype=int)
    scores = np.asarray(scores, dtype=float)
    if len(y) != len(scores) or len(y) == 0:
        raise ValueError("y and scores must be non-empty and equal length")
    if not np.all(np.isfinite(scores)):
        raise ValueError("scores must be finite")
    return y, scores


def roc_auc(y, scores) -> float:
    """Mann-Whitney AUC with tie-averaged ranks."""
    y, scores = _check(y, scores)
    n_pos, n_neg = int(y.sum()), int(len(y) - y.sum())
    if n_pos == 0 or n_neg == 0:
        raise ValueError("ROC-AUC needs both classes")
    order = np.argsort(scores, kind="mergesort")
    ranks = np.empty(len(scores), dtype=float)
    sorted_scores = scores[order]
    i = 0
    while i < len(scores):
        j = i
        while j + 1 < len(scores) and sorted_scores[j + 1] == sorted_scores[i]:
            j += 1
        ranks[order[i:j + 1]] = 0.5 * (i + j) + 1.0  # average rank, 1-based
        i = j + 1
    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2) / (n_pos * n_neg))


def pr_auc(y, scores) -> float:
    """Average precision: step-wise area under the PR curve."""
    y, scores = _check(y, scores)
    n_pos = int(y.sum())
    if n_pos == 0:
        raise ValueError("PR-AUC needs at least one positive")
    order = np.argsort(-scores, kind="mergesort")
    y_sorted = y[order]
    s_sorted = scores[order]
    # Group tied scores: a threshold cannot split ties, so precision is
    # evaluated at group ends. This makes a constant-score ranker score
    # exactly the prevalence, as it should.
    group_end = np.flatnonzero(
        np.concatenate([s_sorted[1:] != s_sorted[:-1], [True]]))
    tp_at_end = np.cumsum(y_sorted)[group_end]
    precision_at_end = tp_at_end / (group_end + 1)
    tp_prev = np.concatenate([[0], tp_at_end[:-1]])
    recall_gain = (tp_at_end - tp_prev) / n_pos
    return float(np.sum(recall_gain * precision_at_end))


def confusion(y, pred):
    y = np.asarray(y, dtype=int)
    pred = np.asarray(pred, dtype=int)
    tp = int(np.sum((y == 1) & (pred == 1)))
    fp = int(np.sum((y == 0) & (pred == 1)))
    fn = int(np.sum((y == 1) & (pred == 0)))
    tn = int(np.sum((y == 0) & (pred == 0)))
    return {"tp": tp, "fp": fp, "fn": fn, "tn": tn}


def precision_recall_f1(y, pred):
    c = confusion(y, pred)
    precision = c["tp"] / (c["tp"] + c["fp"]) if c["tp"] + c["fp"] else 0.0
    recall = c["tp"] / (c["tp"] + c["fn"]) if c["tp"] + c["fn"] else 0.0
    f1 = (2 * precision * recall / (precision + recall)
          if precision + recall else 0.0)
    return {"precision": float(precision), "recall": float(recall),
            "f1": float(f1), **c}


def accuracy(y, pred) -> float:
    y = np.asarray(y, dtype=int)
    pred = np.asarray(pred, dtype=int)
    return float(np.mean(y == pred))


def precision_at_k(y, scores, k: int) -> float:
    """Fraction of the top-k scored transactions that are fraud.

    This is the review-queue metric: analysts can look at k alerts a day.
    """
    y, scores = _check(y, scores)
    if k <= 0 or k > len(y):
        raise ValueError("k must be in [1, len(y)]")
    top = np.argsort(-scores, kind="mergesort")[:k]
    return float(y[top].mean())


def recall_at_k(y, scores, k: int) -> float:
    y, scores = _check(y, scores)
    if k <= 0 or k > len(y):
        raise ValueError("k must be in [1, len(y)]")
    if y.sum() == 0:
        raise ValueError("recall@k needs at least one positive")
    top = np.argsort(-scores, kind="mergesort")[:k]
    return float(y[top].sum() / y.sum())


def brier(y, proba) -> float:
    y, proba = _check(y, proba)
    return float(np.mean((proba - y) ** 2))


def calibration(y, proba, n_bins: int = 10):
    """Equal-width bins over [0, 1]; returns per-bin table + ECE.

    ECE = weighted mean |mean predicted - observed rate| over bins.
    Empty bins are reported with count 0 and skipped in ECE.
    """
    y, proba = _check(y, proba)
    if np.any((proba < 0) | (proba > 1)):
        raise ValueError("probabilities must be in [0, 1]")
    edges = np.linspace(0.0, 1.0, n_bins + 1)
    bins = []
    ece = 0.0
    for b in range(n_bins):
        lo, hi = edges[b], edges[b + 1]
        mask = (proba >= lo) & (proba < hi if b < n_bins - 1 else proba <= hi)
        count = int(mask.sum())
        if count:
            mean_pred = float(proba[mask].mean())
            observed = float(y[mask].mean())
            ece += count / len(y) * abs(mean_pred - observed)
        else:
            mean_pred, observed = None, None
        bins.append({"lo": float(lo), "hi": float(hi), "count": count,
                     "mean_predicted": mean_pred, "observed_rate": observed})
    return {"bins": bins, "ece": float(ece)}


def expected_cost(y, pred, cost_fn: float, cost_fp: float) -> float:
    """Total cost: missed fraud costs cost_fn each, false alarm cost_fp."""
    c = confusion(y, pred)
    return float(c["fn"] * cost_fn + c["fp"] * cost_fp)


def choose_threshold(y, scores, cost_fn: float, cost_fp: float,
                     grid=None):
    """Pick the threshold minimising expected cost on the given (validation)
    data. Returns (threshold, cost). Ties go to the higher threshold (fewer
    alerts for the same cost)."""
    y, scores = _check(y, scores)
    if grid is None:
        grid = np.unique(np.concatenate([
            np.linspace(0.001, 0.999, 999), [1.0001]]))  # 1.0001 = alert nobody
    best_t, best_cost = None, None
    for t in grid:
        cost = expected_cost(y, (scores >= t).astype(int), cost_fn, cost_fp)
        if best_cost is None or cost < best_cost or (cost == best_cost and t > best_t):
            best_t, best_cost = float(t), float(cost)
    return best_t, best_cost
