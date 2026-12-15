"""
Interactive explanations of an IlmartDistill in the style of the EBM of InterpretML, whose code draws them: use
interpret.show(explanation), or explanation.visualize(key) for a single plotly figure.
Requires interpret-core (pip install "ilmart[explain]").

The contributions are those of IlmartDistill.predict_contrib with a background (e.g. the training set): each table is
centred on its mean over the background, so 0 is the average document and the intercept is the mean score.
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
# internal names of InterpretML: the version is bounded in pyproject.toml
from interpret.glassbox._ebm._ebm import EBMExplanation
from interpret.utils._explanation import gen_global_selector, gen_local_selector, gen_perf_dicts

from .ilmart_distill import IlmartDistill, _edges, _table

_DENSITY_BINS = 30


def _check_rows(distilled: IlmartDistill, X: np.ndarray, name: str) -> np.ndarray:
    """X as a 2-D array. Raises ValueError if it has no rows or not the features of the model."""
    X = np.atleast_2d(np.asarray(X))
    if X.shape[0] == 0:
        raise ValueError(f"{name} must have at least one row")
    if X.shape[1] != distilled.model.num_feature():
        raise ValueError(f"{name} has {X.shape[1]} features, but the model has {distilled.model.num_feature()}")
    return X


def _terms(distilled: IlmartDistill,
           feature_names: Sequence[str] | None) -> tuple[list[tuple[int, ...]], list[str], list[str]]:
    """
    Features, name and type of each term of the model: the main effects and then the pairs, by feature index.

    Example:
        >>> import lightgbm as lgbm
        >>> X = np.random.RandomState(0).rand(200, 2)
        >>> distilled = IlmartDistill(lgbm.train({"verbosity": -1, "num_leaves": 4}, lgbm.Dataset(X, X[:, 0]), 3))
        >>> _terms(distilled, ["a", "b"])
        ([(0,)], ['a'], ['continuous'])
    """
    n_features = distilled.model.num_feature()
    if feature_names is None:
        feature_names = [f"feature {feat}" for feat in range(n_features)]
    elif len(feature_names) != n_features:
        raise ValueError(f"feature_names has {len(feature_names)} names, but the model has {n_features} features")
    terms = sorted((feats for feats in distilled.hist if feats), key=lambda feats: (len(feats), feats))
    if not terms:
        raise ValueError("The model does not use any feature")
    names = [" & ".join(str(feature_names[feat]) for feat in feats) for feats in terms]
    return terms, names, ["continuous" if len(feats) == 1 else "interaction" for feats in terms]


def explain_global(distilled: IlmartDistill,
                   background: np.ndarray,
                   feature_names: Sequence[str] | None = None,
                   name: str | None = None) -> EBMExplanation:
    """
    Importance of each term (its mean absolute contribution over the background), step curve of each main effect with
    the distribution of the feature in the background, and heatmap of each pair. Raises ValueError if a value of the
    background is missing (NaN).

    Example:
        >>> import lightgbm as lgbm
        >>> X = np.random.RandomState(0).rand(200, 2)
        >>> distilled = IlmartDistill(lgbm.train({"verbosity": -1, "num_leaves": 4}, lgbm.Dataset(X, X[:, 0]), 3))
        >>> explanation = explain_global(distilled, background=X)
        >>> explanation.data()["names"]  # the summary; data(i) and visualize(i) give the i-th term
        ['feature 0']
    """
    background = _check_rows(distilled, background, "background")
    terms, names, types = _terms(distilled, feature_names)

    tables = [_table(distilled, feats, background) for feats in terms]
    scores_range = (min(table.min() for table in tables), max(table.max() for table in tables))
    importances = [float(np.abs(table[tuple(distilled._bins(background, feat) for feat in feats)]).mean())
                   for feats, table in zip(terms, tables)]

    specific = []
    for feats, table in zip(terms, tables):
        edges = [list(_edges(distilled, feat, background)) for feat in feats]
        if len(feats) == 1:
            counts, count_edges = np.histogram(background[:, feats[0]].astype(np.float64), bins=_DENSITY_BINS)
            specific.append({"type": "univariate", "names": edges[0], "scores": table, "scores_range": scores_range,
                             "upper_bounds": None, "lower_bounds": None,
                             "density": {"names": list(count_edges), "scores": list(counts)}})
        else:
            specific.append({"type": "interaction", "left_names": edges[0], "right_names": edges[1], "scores": table,
                             "scores_range": scores_range})

    unique_counts = [np.unique(background[:, feats[0]]).size for feats in terms if len(feats) == 1]
    return EBMExplanation("global",
                          {"overall": {"type": "univariate", "names": names, "scores": importances},
                           "specific": specific},
                          feature_names=names,
                          feature_types=types,
                          name=name or "ILMART global",
                          selector=gen_global_selector(len(unique_counts), names, types, unique_counts, None))


def explain_local(distilled: IlmartDistill,
                  X: np.ndarray,
                  background: np.ndarray,
                  y: np.ndarray | None = None,
                  feature_names: Sequence[str] | None = None,
                  name: str | None = None) -> EBMExplanation:
    """
    Contribution of each term to the score of each row of X (a 2-D array, or a single row as a 1-D array). For each
    row the contributions and the intercept sum to the score. Raises ValueError if a value is missing (NaN).

    y, the relevance labels, is only displayed. Labels and scores of a ranker are not on the same scale, so the
    residuals that interpret.show lists next to them have no meaning.

    Example:
        >>> import lightgbm as lgbm
        >>> X = np.random.RandomState(0).rand(200, 2)
        >>> distilled = IlmartDistill(lgbm.train({"verbosity": -1, "num_leaves": 4}, lgbm.Dataset(X, X[:, 0]), 3))
        >>> row = explain_local(distilled, X[:5], background=X).data(0)
        >>> bool(np.isclose(sum(row["scores"]) + row["extra"]["scores"][0], distilled.predict(X[:1])[0]))
        True
    """
    X = _check_rows(distilled, X, "X")
    background = _check_rows(distilled, background, "background")
    terms, names, types = _terms(distilled, feature_names)
    if y is not None:
        y = np.atleast_1d(np.asarray(y, dtype=np.float64))
        if y.shape != (X.shape[0],):
            raise ValueError(f"y has shape {y.shape}, but X has {X.shape[0]} rows")

    contrib = distilled.predict_contrib(X, background)
    intercept = float(contrib[()][0])
    perf = gen_perf_dicts(distilled.predict(X), y, False)
    specific = [{"type": "univariate",
                 "names": list(names),
                 "scores": [float(contrib[feats][row]) for feats in terms],
                 "values": [float(X[row, feats[0]]) if len(feats) == 1 else "" for feats in terms],
                 "extra": {"names": ["Intercept"], "scores": [intercept], "values": [1]},
                 "perf": perf[row]}
                for row in range(X.shape[0])]
    return EBMExplanation("local",
                          {"overall": None, "specific": specific},
                          feature_names=names,
                          feature_types=types,
                          name=name or "ILMART local",
                          selector=gen_local_selector(specific, is_classification=False))
