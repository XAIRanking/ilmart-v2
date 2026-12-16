"""
Distillation of an interpretable model into one lookup table for each feature (or pair of features).
"""
from __future__ import annotations

from collections import defaultdict
from math import factorial
from pathlib import Path

import lightgbm as lgbm
import numpy as np

from .utils import iter_split_nodes


class IlmartDistill:
    """
    The additive model of an interpretable LightGBM booster, stored as one table of scores for each tuple of features
    used by its trees. For models without categorical features or missing values, `predict` gives the same scores as
    `booster.predict`.

    Attributes
    ----------
    splitting_values : for each feature, [-inf, sorted thresholds, inf]. The i-th bin is (values[i], values[i + 1]].
    feat_used : the set of the (sorted) tuples of features used by the trees, i.e. the keys of hist.
    hist : for each tuple of features, the array of the scores of their bins. The empty tuple, present only if the
        model has trees without splits, holds the constant score.

    Example:
        >>> import numpy as np
        >>> import lightgbm as lgbm
        >>> X = np.random.RandomState(0).rand(200, 2)
        >>> booster = lgbm.train({"verbosity": -1, "num_leaves": 4}, lgbm.Dataset(X, X[:, 0] + X[:, 1]), 5)
        >>> distilled = IlmartDistill(booster)
        >>> bool(np.allclose(distilled.predict(X), booster.predict(X)))
        True
    """
    FEAT_MIN = -np.inf
    FEAT_MAX = np.inf

    def __init__(self, model: lgbm.Booster, n_sample: int | None = None):
        """
        Build the tables from the trees of model. Raises ValueError for categorical splits.

        n_sample is not used, it is kept for compatibility.

        Example:
            >>> import numpy as np
            >>> import lightgbm as lgbm
            >>> X = np.random.RandomState(0).rand(200, 2)
            >>> booster = lgbm.train({"verbosity": -1, "num_leaves": 4}, lgbm.Dataset(X, X[:, 0]), 3)
            >>> sorted(IlmartDistill(booster).hist, key=len)
            [(0,)]
        """
        self.model = model
        self._distill()

    def _distill(self) -> None:
        """
        Fill splitting_values, feat_used and hist from the trees of the model. The value of each leaf is added to the
        bins that it covers, tree by tree.

        Example:
            >>> import numpy as np
            >>> import lightgbm as lgbm
            >>> X = np.random.RandomState(0).rand(200, 2)
            >>> booster = lgbm.train({"verbosity": -1, "num_leaves": 4}, lgbm.Dataset(X, X[:, 0]), 3)
            >>> distilled = IlmartDistill(booster)
            >>> sorted(distilled.splitting_values)
            [0]
        """
        trees = [tree["tree_structure"] for tree in self.model.dump_model()["tree_info"]]

        thresholds = defaultdict(set)
        feats_per_tree = []
        for tree in trees:
            feats = set()
            for node in iter_split_nodes(tree):
                if node["decision_type"] != "<=":
                    raise ValueError("Categorical splits are not supported")
                feats.add(node["split_feature"])
                thresholds[node["split_feature"]].add(node["threshold"])
            feats_per_tree.append(tuple(sorted(feats)))

        self.splitting_values = {feat: [self.FEAT_MIN, *sorted(values), self.FEAT_MAX]
                                 for feat, values in thresholds.items()}
        positions = {feat: {value: i for i, value in enumerate(values)}
                     for feat, values in self.splitting_values.items()}

        self.feat_used = set(feats_per_tree)
        self.hist = {feats: np.zeros([len(self.splitting_values[feat]) - 1 for feat in feats])
                     for feats in self.feat_used}

        # walk each tree, narrowing the range of bins of each feature at every split, and add each leaf value to the
        # bins that it covers
        for tree, feats in zip(trees, feats_per_tree):
            hist = self.hist[feats]
            stack = [(tree, [(0, size) for size in hist.shape])]
            while stack:
                node, bounds = stack.pop()
                if "split_feature" not in node:
                    hist[tuple(slice(start, end) for start, end in bounds)] += node["leaf_value"]
                    continue
                feat = node["split_feature"]
                axis = feats.index(feat)
                position = positions[feat][node["threshold"]]
                start, end = bounds[axis]
                for child, child_bounds in (("left_child", (start, min(end, position))),
                                            ("right_child", (max(start, position), end))):
                    new_bounds = list(bounds)
                    new_bounds[axis] = child_bounds
                    stack.append((node[child], new_bounds))

    def predict(self, X: np.ndarray) -> np.ndarray:
        """
        Score of each row of X: the sum of the table lookups of the feature tuples. Raises ValueError if a value used
        by the tables is missing (NaN).

        Example:
            >>> import numpy as np
            >>> import lightgbm as lgbm
            >>> X = np.random.RandomState(0).rand(200, 2)
            >>> booster = lgbm.train({"verbosity": -1, "num_leaves": 4}, lgbm.Dataset(X, X[:, 0]), 3)
            >>> IlmartDistill(booster).predict(X[:2]).shape
            (2,)
        """
        X = np.asarray(X)
        res = np.zeros(X.shape[0])
        for feats, hist in self.hist.items():
            res += hist[tuple(self._bins(X, feat) for feat in feats)]
        return res

    def _bins(self, X: np.ndarray, feat: int) -> np.ndarray:
        """
        Index of the bin of feature feat for each row of X. Raises ValueError if a value is missing (NaN).
        """
        values = X[:, feat].astype(np.float64)
        if np.isnan(values).any():
            raise ValueError("Missing values are not supported")
        return np.searchsorted(self.splitting_values[feat][1:-1], values, side="left")

    def predict_contrib(self, X: np.ndarray, background: np.ndarray | None = None) -> dict[tuple[int, ...], np.ndarray]:
        """
        Contribution of each table to the score of each row of X (a 2-D array, or a single row as a 1-D array): for
        every tuple of features of the model, (j,) for a main effect and (j, k) for a pair, the array of its values,
        one per row. The empty tuple () holds the baseline. For each row the values sum to predict(X).

        Without background, the contributions are the raw table lookups and the baseline is the constant of the trees
        without splits (0 if there are none). The tables of an additive model are defined up to a constant, so these
        values only mean something relative to each other within the same table.

        With background (e.g. the training set), each table is centred on its mean over the background, so a
        contribution is the change of the score with respect to the average row, and the baseline is
        mean(predict(background)). For a main effect this is its SHAP value (see predict_explain); a pair is kept as
        a whole instead of being split between its two features.

        Raises ValueError if a value used by the tables is missing (NaN), or if background has no rows.

        Example:
            >>> import numpy as np
            >>> import lightgbm as lgbm
            >>> X = np.random.RandomState(0).rand(200, 3)
            >>> booster = lgbm.train({"verbosity": -1, "num_leaves": 4}, lgbm.Dataset(X, X[:, 0] + X[:, 1]), 5)
            >>> distilled = IlmartDistill(booster)
            >>> raw = distilled.predict_contrib(X[:5])
            >>> bool(np.allclose(sum(raw.values()), distilled.predict(X[:5])))
            True
            >>> centred = distilled.predict_contrib(X[:5], background=X)
            >>> bool(np.allclose(centred[()], distilled.predict(X).mean()))
            True
            >>> bool(np.allclose(sum(centred.values()), distilled.predict(X[:5])))
            True
        """
        X = np.atleast_2d(np.asarray(X))
        n_rows = X.shape[0]
        contrib = {}
        baseline = 0.0
        if background is not None:
            background = np.atleast_2d(np.asarray(background))
            if background.shape[0] == 0:
                raise ValueError("background must have at least one row")

        for feats, hist in self.hist.items():
            if not feats:
                baseline += float(hist)
                continue
            values = hist[tuple(self._bins(X, feat) for feat in feats)]
            if background is not None:
                mean = hist[tuple(self._bins(background, feat) for feat in feats)].mean()
                values = values - mean
                baseline += mean
            contrib[feats] = values

        contrib[()] = np.full(n_rows, baseline)
        return contrib

    def predict_explain(self, X: np.ndarray, background: np.ndarray) -> dict[int, np.ndarray]:
        """
        Exact (interventional) SHAP values of each feature of the model for each row of X (a 2-D array, or a single
        row as a 1-D array), with background as the reference data, e.g. the training set. background is required:
        explaining a row against itself would give all zeros. Returns, for every feature index of the model, the
        array of its values, one per row; the features not used by any tree get zeros. For each row the values sum to
        predict(X) - mean(predict(background)), and they are the same values as
        shap.TreeExplainer(booster, data=background, feature_perturbation="interventional").shap_values(X).

        Each table is a function of its features only, so the SHAP value of a feature is the sum, over the tables
        that contain it, of its Shapley value in that table, where the value of a coalition S of the features of the
        table is the mean of the table over the background, with the features of S fixed to the values of the row.
        Raises ValueError if a value used by the tables is missing (NaN).

        Example:
            >>> import numpy as np
            >>> import lightgbm as lgbm
            >>> X = np.random.RandomState(0).rand(200, 3)
            >>> booster = lgbm.train({"verbosity": -1, "num_leaves": 4}, lgbm.Dataset(X, X[:, 0] + X[:, 1]), 5)
            >>> distilled = IlmartDistill(booster)
            >>> shap_values = distilled.predict_explain(X[:5], background=X)
            >>> sorted(shap_values)
            [0, 1, 2]
            >>> bool(np.allclose(sum(shap_values.values()), distilled.predict(X[:5]) - distilled.predict(X).mean()))
            True
        """
        X = np.atleast_2d(np.asarray(X))
        background = np.atleast_2d(np.asarray(background))
        if background.shape[0] == 0: raise ValueError("background must have at least one row")
        n_rows = X.shape[0]
        shap_values = {feat: np.zeros(n_rows) for feat in range(self.model.num_feature())}

        for feats, hist in self.hist.items():
            k = len(feats)
            if k == 0: continue  # the constant goes into the expected value, not into any feature
            x_bins = [self._bins(X, feat) for feat in feats]
            bg_bins = [self._bins(background, feat) for feat in feats]

            # value of each coalition (bitmask over the positions in feats), one per row of X
            values = {}
            for mask in range(1 << k):
                fixed = [i for i in range(k) if mask >> i & 1]
                free = [i for i in range(k) if not mask >> i & 1]
                # joint distribution of the bins of the free features in the background
                probs = np.zeros([hist.shape[i] for i in free])
                np.add.at(probs, tuple(bg_bins[i] for i in free), 1.0 / background.shape[0])
                # put the fixed axes first, select the bins of each row, then average over the free axes
                table = np.transpose(hist, fixed + free)[tuple(x_bins[i] for i in fixed)]
                if fixed:
                    values[mask] = np.tensordot(table, probs, axes=len(free)) if free else table
                else:
                    values[mask] = np.full(n_rows, np.sum(table * probs))

            # Shapley weights |S|! (k - |S| - 1)! / k!
            for i, feat in enumerate(feats):
                for mask in range(1 << k):
                    if mask >> i & 1:
                        continue
                    size = bin(mask).count("1")
                    weight = factorial(size) * factorial(k - size - 1) / factorial(k)
                    shap_values[feat] += weight * (values[mask | 1 << i] - values[mask])
        return shap_values

    def expected_contribution(self) -> dict[tuple[int, ...], float]:
        """
        For each tuple of features, the mean absolute score of its table (the expected contribution, the bins weighted
        uniformly).

        Example:
            >>> import numpy as np
            >>> import lightgbm as lgbm
            >>> X = np.random.RandomState(0).rand(200, 2)
            >>> booster = lgbm.train({"verbosity": -1, "num_leaves": 4}, lgbm.Dataset(X, X[:, 0]), 3)
            >>> contributions = IlmartDistill(booster).expected_contribution()
            >>> all(value >= 0 for value in contributions.values())
            True
        """
        return {feats: np.abs(hist).mean() for feats, hist in self.hist.items()}

    def export(self, file_out: str | Path) -> None:
        """
        Save the tables in a text file: number of features of the model and number of tables, then for each table the
        number of its features, their indices, the splitting values of each one and the flattened scores.

        Example:
            >>> import numpy as np
            >>> import lightgbm as lgbm
            >>> X = np.random.RandomState(0).rand(200, 2)
            >>> booster = lgbm.train({"verbosity": -1, "num_leaves": 4}, lgbm.Dataset(X, X[:, 0]), 3)
            >>> IlmartDistill(booster).export("distilled.txt")  # doctest: +SKIP
        """
        with open(file_out, "w") as f:
            f.write(f"{self.model.num_feature()}\n")
            f.write(f"{len(self.hist)}\n")

            for feats, scores in self.hist.items():
                f.write(f"{len(feats)}\n")
                for feat in feats:
                    f.write(f"{feat}\n")
                for feat in feats:
                    f.write(f"{' '.join(str(v) for v in self.splitting_values[feat])}\n")

                f.write(f"{' '.join(str(v) for v in scores.flatten())}\n")


def _edges(distilled: IlmartDistill, feat: int, background: np.ndarray | None) -> np.ndarray:
    """
    Finite edges of the bins of feat: the thresholds, plus the range of the background (or a margin of 10% of the
    range of the thresholds) at both ends.

    Example:
        >>> import numpy as np
        >>> import lightgbm as lgbm
        >>> X = np.random.RandomState(0).rand(200, 1)
        >>> distilled = IlmartDistill(lgbm.train({"verbosity": -1, "num_leaves": 3}, lgbm.Dataset(X, X[:, 0]), 1))
        >>> edges = _edges(distilled, 0, X)
        >>> len(edges) == distilled.hist[(0,)].shape[0] + 1, bool(np.all(np.diff(edges) > 0))
        (True, True)
    """
    inner = np.asarray(distilled.splitting_values[feat][1:-1], dtype=float)
    pad = 0.1 * (inner[-1] - inner[0]) if inner[-1] > inner[0] else max(abs(inner[0]) * 0.1, 1.0)
    lo, hi = inner[0] - pad, inner[-1] + pad
    if background is not None:
        values = np.asarray(background, dtype=float)[:, feat]
        # the outer bins must keep a positive width
        lo, hi = min(values.min(), inner[0] - 1e-3 * pad), max(values.max(), inner[-1] + 1e-3 * pad)
    return np.concatenate([[lo], inner, [hi]])


def _table(distilled: IlmartDistill, feats: tuple[int, ...], background: np.ndarray | None) -> np.ndarray:
    """The table of feats, centred on its mean over the background if given."""
    hist = distilled.hist[feats]
    if background is None:
        return hist
    return hist - hist[tuple(distilled._bins(background, feat) for feat in feats)].mean()
