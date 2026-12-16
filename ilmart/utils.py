"""
Inspection of the features used by the trees of a LightGBM model.
"""
from __future__ import annotations

from collections.abc import Iterator
from typing import Any

import lightgbm as lgbm


def iter_split_nodes(tree_structure: dict[str, Any]) -> Iterator[dict[str, Any]]:
    """
    Yield the internal nodes of a tree, as found in Booster.dump_model().

    Example:
        >>> tree = {"split_feature": 0, "left_child": {"leaf_value": 1.0},
        ...         "right_child": {"split_feature": 1, "left_child": {"leaf_value": 2.0},
        ...                         "right_child": {"leaf_value": 3.0}}}
        >>> [node["split_feature"] for node in iter_split_nodes(tree)]
        [0, 1]
    """
    stack = [tree_structure]
    while stack:
        node = stack.pop()
        if "split_feature" in node:
            yield node
            stack.append(node["left_child"])
            stack.append(node["right_child"])


def _features_per_tree(model: lgbm.Booster) -> list[tuple[str, ...]]:
    """
    The sorted names of the features used by each tree.

    Example:
        >>> import numpy as np
        >>> X = np.random.RandomState(0).rand(100, 2)
        >>> booster = lgbm.train({"verbosity": -1}, lgbm.Dataset(X, X[:, 0]), num_boost_round=2)
        >>> _features_per_tree(booster)
        [('Column_0',), ('Column_0',)]
    """
    dump = model.dump_model()
    names = dump["feature_names"]
    return [tuple(sorted({names[node["split_feature"]] for node in iter_split_nodes(tree["tree_structure"])}))
            for tree in dump["tree_info"]]


def get_effects(model: lgbm.Booster, n: int) -> set[tuple[str, ...]]:
    """
    Parameters
    ----------
    model: the model to inspect
    n: 1 for main effects, 2 for interaction effects of 2 variables, >2 for interaction effects of higher order

    Returns
    -------
    The set of tuples of feature names used to represent each effect

    Example:
        >>> import numpy as np
        >>> X = np.random.RandomState(0).rand(100, 2)
        >>> booster = lgbm.train({"verbosity": -1}, lgbm.Dataset(X, X[:, 0]), num_boost_round=2)
        >>> get_effects(booster, 1)
        {('Column_0',)}
    """
    return {feats for feats in _features_per_tree(model) if len(feats) == n}


def is_interpretable(model: lgbm.Booster) -> bool:
    """
    True if no tree uses more than two features and the features of each pair are also main effects (hierarchical
    principle).

    Example:
        >>> import numpy as np
        >>> X = np.random.RandomState(0).rand(100, 2)
        >>> booster = lgbm.train({"verbosity": -1}, lgbm.Dataset(X, X[:, 0]), num_boost_round=2)
        >>> is_interpretable(booster)
        True
    """
    effects = set(_features_per_tree(model))
    if any(len(feats) > 2 for feats in effects):
        return False
    return all((feat,) in effects for feats in effects if len(feats) == 2 for feat in feats)
