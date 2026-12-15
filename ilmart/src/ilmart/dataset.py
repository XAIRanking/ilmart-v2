"""
Minimal Learning-to-Rank dataset support.
"""
from __future__ import annotations

from collections.abc import Iterator
from pathlib import Path
from typing import Any

import numpy as np
from sklearn.datasets import load_svmlight_file


class Dataset:
    """
    A LtR dataset in which the documents of each query are stored contiguously.

    Attributes
    ----------
    X : array of shape (n_instances, n_features), float32
    y : array of shape (n_instances,), float32
    query_ids : array of shape (n_queries,), in order of appearance
    query_offsets : array of shape (n_queries + 1,), the i-th query spans [query_offsets[i], query_offsets[i + 1])

    Example:
        >>> import numpy as np
        >>> X = np.arange(8, dtype=np.float32).reshape(4, 2)
        >>> data = Dataset(X, np.array([1, 0, 0, 2], dtype=np.float32), np.array([5, 5, 9, 9]))
        >>> data.n_queries, data.query_offsets.tolist()
        (2, [0, 2, 4])
    """

    def __init__(self, X: np.ndarray, y: np.ndarray, query_ids: np.ndarray, name: str | None = None):
        """
        query_ids contains the query id of each instance. It raises ValueError if the sizes do not match or if the
        documents of a query are not contiguous.

        Example:
            >>> import numpy as np
            >>> Dataset(np.zeros((2, 1)), np.zeros(2), np.array([1, 2, 1]))
            Traceback (most recent call last):
            ...
            ValueError: query_ids has wrong size. Expected 2 but got 3
        """
        query_ids = np.asarray(query_ids)
        if query_ids.size != X.shape[0]:
            raise ValueError(f"query_ids has wrong size. Expected {X.shape[0]} but got {query_ids.size}")

        # positions where a new query starts
        starts = np.concatenate(([0], np.flatnonzero(query_ids[1:] != query_ids[:-1]) + 1))[:query_ids.size]
        self.query_ids = query_ids[starts]
        if np.unique(self.query_ids).size != self.query_ids.size:
            raise ValueError("The documents of each query must be contiguous")
        self.query_offsets = np.append(starts, query_ids.size)
        self.X = X
        self.y = y
        self.name = name if name is not None else f"Dataset {X.shape}"
        self.n_instances = y.size
        self.n_features = X.shape[1]
        self.n_queries = self.query_ids.size

    @staticmethod
    def load(path: str | Path, name: str | None = None, n_features: int | None = None) -> Dataset:
        """
        Load a file in svmlight/LETOR format (feature ids start from 1). By default the number of features is the
        highest id in the file: pass n_features if some files may not contain the last features.

        Example:
            >>> data = Dataset.load("train.txt", n_features=136)  # doctest: +SKIP
        """
        X, y, query_ids = load_svmlight_file(str(path), dtype=np.float32, zero_based=False, query_id=True,
                                             n_features=n_features)
        return Dataset(X.toarray(), y.astype(np.float32), query_ids, name)

    def query_iterator(self) -> Iterator[tuple[Any, int, int]]:
        """
        Yield (query_id, start_offset, end_offset) for each query.

        Example:
            >>> import numpy as np
            >>> data = Dataset(np.zeros((3, 1)), np.zeros(3), np.array([4, 4, 8]))
            >>> [(int(query), start, end) for query, start, end in data.query_iterator()]
            [(4, 0, 2), (8, 2, 3)]
        """
        for i in range(self.n_queries):
            yield self.query_ids[i], self.query_offsets[i], self.query_offsets[i + 1]

    def get_query_sizes(self) -> np.ndarray:
        """
        Number of documents of each query, in order of appearance.

        Example:
            >>> import numpy as np
            >>> Dataset(np.zeros((3, 1)), np.zeros(3), np.array([4, 4, 8])).get_query_sizes().tolist()
            [2, 1]
        """
        return np.ediff1d(self.query_offsets)

    def __str__(self) -> str:
        return self.name
