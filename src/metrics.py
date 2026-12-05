# src/metrics.py -- same metrics for ML models and the rule engine.
# Never accuracy: only ~1 in 1,000 transactions is laundering.
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score


def recall_at_top_pct(y, score, pct=0.01):
    """Share of all laundering caught in the top `pct` highest-scored rows."""
    y, score = np.asarray(y), np.asarray(score)
    k = max(1, int(len(y) * pct))
    top = np.argsort(-score, kind="stable")[:k]
    return float(y[top].sum() / max(1, y.sum()))


def precision_at_k(y, score, k=100):
    y, score = np.asarray(y), np.asarray(score)
    top = np.argsort(-score, kind="stable")[:k]
    return float(y[top].mean())


def summarize(y, score):
    y = np.asarray(y)
    return {
        "pr_auc": float(average_precision_score(y, score)),
        "roc_auc": float(roc_auc_score(y, score)),
        "recall_at_top_1pct": recall_at_top_pct(y, score, 0.01),
        "precision_at_top_1pct": float(precision_at_k(y, score, max(1, int(len(y) * 0.01)))),
        "precision_at_100": precision_at_k(y, score, 100),
        "n": int(len(y)),
        "n_laundering": int(y.sum()),
    }
