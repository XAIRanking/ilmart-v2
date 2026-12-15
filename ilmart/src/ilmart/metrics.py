"""
NDCG, computed as in rankeval.
"""
from __future__ import annotations

import numpy as np

from .dataset import Dataset


class NDCG:
    """
    Normalized Discounted Cumulative Gain, averaged over the queries of a dataset.

    Example:
        >>> import numpy as np
        >>> from ilmart.dataset import Dataset
        >>> X = np.zeros((4, 1), dtype=np.float32)
        >>> data = Dataset(X, np.array([2, 0, 1, 0], dtype=np.float32), np.array([1, 1, 2, 2]))
        >>> mean_ndcg, per_query = NDCG(cutoff=2).eval(data, np.array([0.9, 0.1, 0.2, 0.5]))
        >>> [round(float(score), 4) for score in per_query]
        [1.0, 0.6309]
    """

    def __init__(self, cutoff: int | None = None, no_relevant_results: float = 1.0, implementation: str = "exp"):
        """
        Parameters
        ----------
        cutoff: the number of top results considered for each query (None for all)
        no_relevant_results: value of the metric for queries without relevant documents
        implementation: "exp" (gain 2^label - 1) or "flat" (gain equal to the label)

        Example:
            >>> NDCG(cutoff=10, implementation="flat").implementation
            'flat'
            >>> NDCG(implementation="log")
            Traceback (most recent call last):
            ...
            ValueError: implementation must be "exp" or "flat"
        """
        if implementation not in ("exp", "flat"):
            raise ValueError('implementation must be "exp" or "flat"')
        self.cutoff = cutoff
        self.no_relevant_results = no_relevant_results
        self.implementation = implementation

    def _dcg(self, y: np.ndarray, y_pred: np.ndarray) -> float:
        """
        DCG of the documents of one query, ordered by decreasing y_pred and truncated at the cutoff.

        Example:
            >>> import numpy as np
            >>> float(NDCG(cutoff=1, implementation="flat")._dcg(np.array([1.0, 3.0]), np.array([0.2, 0.7])))
            3.0
        """
        order = np.argsort(y_pred)[::-1][:self.cutoff]
        gain = y[order]
        if self.implementation == "exp":
            gain = np.exp2(gain) - 1.0
        return (gain / np.log2(np.arange(2, order.size + 2))).sum()

    def eval_per_query(self, y: np.ndarray, y_pred: np.ndarray) -> float:
        """
        NDCG of a single query, i.e. its DCG divided by the ideal DCG (obtained by ranking by the labels).

        Example:
            >>> import numpy as np
            >>> ndcg = NDCG(cutoff=2)
            >>> round(ndcg.eval_per_query(np.array([2.0, 0.0, 1.0]), np.array([0.9, 0.1, 0.5])), 4)
            1.0
        """
        # the ideal DCG is stored in single precision, as done by rankeval
        ideal = np.float32(self._dcg(y, y))
        if ideal == 0:
            return self.no_relevant_results
        return self._dcg(y, y_pred) / ideal

    def eval(self, dataset: Dataset, y_pred: np.ndarray) -> tuple[float, np.ndarray]:
        """
        Return the average score and the score of each query.

        Example:
            >>> import numpy as np
            >>> from ilmart.dataset import Dataset
            >>> X = np.zeros((3, 1), dtype=np.float32)
            >>> data = Dataset(X, np.array([1, 0, 2], dtype=np.float32), np.array([7, 7, 7]))
            >>> mean_ndcg, per_query = NDCG().eval(data, np.array([0.1, 0.2, 0.3]))
            >>> round(float(mean_ndcg), 4)
            0.9639
        """
        scores = np.array([self.eval_per_query(dataset.y[start:end], y_pred[start:end])
                           for _, start, end in dataset.query_iterator()], dtype=np.float32)
        return np.nanmean(scores), scores
