import numpy as np


def auroc(y_true, scores):
    """Rank-based AUROC, equivalent to sklearn.metrics.roc_auc_score (handles ties)."""
    y = np.asarray(y_true).astype(np.int64).ravel()
    s = np.asarray(scores, dtype=np.float64).ravel()
    n = y.size
    n_pos = int((y == 1).sum())
    n_neg = n - n_pos
    if n_pos == 0 or n_neg == 0:
        return float("nan")

    order = np.argsort(s, kind="mergesort")
    sorted_s = s[order]
    group = np.r_[0, np.cumsum(np.diff(sorted_s) != 0)]
    counts = np.bincount(group)
    sum_pos_rank = np.bincount(group, weights=np.arange(1, n + 1))
    avg_rank = sum_pos_rank / counts
    ranks = np.empty(n, dtype=np.float64)
    ranks[order] = avg_rank[group]

    return float((ranks[y == 1].sum() - n_pos * (n_pos + 1) / 2.0) / (n_pos * n_neg))


def prf(y_true, y_pred):
    y = np.asarray(y_true).astype(bool)
    p = np.asarray(y_pred).astype(bool)
    tp = int((y & p).sum())
    fp = int((~y & p).sum())
    fn = int((y & ~p).sum())
    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else 0.0
    return precision, recall, f1


def dice_iou(pred, gt):
    p = np.asarray(pred).astype(bool)
    g = np.asarray(gt).astype(bool)
    inter = int((p & g).sum())
    ps, gs = int(p.sum()), int(g.sum())
    dice = 2.0 * inter / (ps + gs) if ps + gs else 1.0
    union = int((p | g).sum())
    iou = inter / union if union else 1.0
    return dice, iou


def top_fraction_mean(score_map, fraction=0.01):
    """Image-level score: mean of the highest `fraction` of pixel scores."""
    flat = np.asarray(score_map, dtype=np.float64).ravel()
    k = max(1, int(round(flat.size * fraction)))
    idx = np.argpartition(flat, -k)[-k:]
    return float(flat[idx].mean())
