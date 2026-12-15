"""MRR, RBP and the evaluation of one split. NDCG comes from ilmart.metrics."""
from __future__ import annotations

import numpy as np

from ilmart.dataset import Dataset
from ilmart.metrics import NDCG


def _ranked_labels(data: Dataset, y_pred: np.ndarray):
    """Labels of each query, ordered by decreasing score (same ordering as NDCG)."""
    for start, end in zip(data.query_offsets[:-1], data.query_offsets[1:]):
        yield data.y[start:end][np.argsort(y_pred[start:end])[::-1]]


def mrr(data: Dataset, y_pred: np.ndarray) -> float:
    """
    Mean reciprocal rank of the first document with label > 0 (0 for a query without relevant documents).

    Example:
        >>> import numpy as np
        >>> d = Dataset(np.zeros((2, 1)), np.array([0.0, 1.0]), np.array([1, 1]))
        >>> mrr(d, np.array([1.0, 0.0]))
        0.5
    """
    values = []
    for labels in _ranked_labels(data, y_pred):
        hits = np.flatnonzero(labels > 0)
        values.append(1.0 / (hits[0] + 1) if hits.size else 0.0)
    return float(np.mean(values))


def rbp(data: Dataset, y_pred: np.ndarray, p: float = 0.8, k: int = 10, max_label: float = 1.0) -> float:
    """
    Rank-biased precision at k, (1-p) * sum_j p^(j-1) * label_j / max_label, averaged over the queries.

    Example:
        >>> import numpy as np
        >>> d = Dataset(np.zeros((2, 1)), np.array([1.0, 0.0]), np.array([1, 1]))
        >>> round(rbp(d, np.array([1.0, 0.0])), 2)
        0.2
    """
    weights = (1 - p) * p ** np.arange(k)
    values = []
    for labels in _ranked_labels(data, y_pred):
        top = labels[:k] / max_label
        values.append(float(top @ weights[:top.size]))
    return float(np.mean(values))


def evaluate_split(data: Dataset, y_pred: np.ndarray, max_label: float) -> dict[str, float]:
    """NDCG@5/10/15, MRR and RBP@10 (p=0.8) of the predictions on a split."""
    out = {f"ndcg{c}": float(NDCG(cutoff=c).eval(data, y_pred)[0]) for c in (5, 10, 15)}
    out["mrr"] = mrr(data, y_pred)
    out["rbp10"] = rbp(data, y_pred, p=0.8, k=10, max_label=max_label)
    return out
