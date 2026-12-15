"""
Plots of the lookup tables of an IlmartDistill: one step curve for each main effect, one heatmap for each pair.
Requires matplotlib (pip install "ilmart[plot]").

Without background the raw tables are drawn: each one is defined up to a constant, so only its shape is meaningful.
With background (e.g. the training set) each table is centred on its mean over the background, as in
IlmartDistill.predict_contrib, so 0 is the average row and the curves of different features are comparable.
"""
from __future__ import annotations

from collections.abc import Sequence

import matplotlib.pyplot as plt
import numpy as np
from matplotlib.axes import Axes
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.figure import Figure

from .ilmart_distill import IlmartDistill, _edges, _table

_LINE = "#257de0"
_TEXT_SECONDARY = "#666666"
_GRID = "#e5e5e5"
# diverging: blue (negative) - neutral gray - red (positive)
_DIVERGING = LinearSegmentedColormap.from_list("ilmart_diverging", ["#257de0", "#efefef", "#ec4647"])


def _name(feat: int, feature_names: Sequence[str] | None) -> str:
    return str(feature_names[feat]) if feature_names is not None else f"feature {feat}"


def _style(ax: Axes) -> None:
    ax.grid(True, color=_GRID, linewidth=0.8)
    ax.set_axisbelow(True)
    for side in ("top", "right"):
        ax.spines[side].set_visible(False)
    for side in ("left", "bottom"):
        ax.spines[side].set_color(_TEXT_SECONDARY)
    ax.tick_params(colors=_TEXT_SECONDARY, labelsize=9)


def plot_main_effect(distilled: IlmartDistill,
                     feat: int,
                     background: np.ndarray | None = None,
                     feature_names: Sequence[str] | None = None,
                     ax: Axes | None = None) -> Axes:
    """
    Step curve of the main effect of feat: the score that the table adds for each value of the feature. Raises
    KeyError if feat is not a main effect of the model.

    Example:
        >>> import numpy as np
        >>> import lightgbm as lgbm
        >>> X = np.random.RandomState(0).rand(200, 2)
        >>> distilled = IlmartDistill(lgbm.train({"verbosity": -1, "num_leaves": 4}, lgbm.Dataset(X, X[:, 0]), 3))
        >>> plot_main_effect(distilled, 0, background=X).get_xlabel()
        'feature 0'
    """
    background = None if background is None else np.atleast_2d(np.asarray(background))
    if ax is None:
        _, ax = plt.subplots(figsize=(4.5, 3))
    values = _table(distilled, (feat,), background)
    ax.stairs(values, _edges(distilled, feat, background), color=_LINE, linewidth=2, baseline=None)
    if background is not None:
        ax.axhline(0, color=_TEXT_SECONDARY, linewidth=0.8, linestyle="--")
    _style(ax)
    ax.set_xlabel(_name(feat, feature_names), color=_TEXT_SECONDARY)
    ax.set_ylabel("contribution to the score" + (" (centred)" if background is not None else ""),
                  color=_TEXT_SECONDARY, fontsize=9)
    return ax


def plot_main_effects(distilled: IlmartDistill,
                      background: np.ndarray | None = None,
                      feature_names: Sequence[str] | None = None,
                      ncols: int = 3,
                      sharey: bool = True) -> Figure:
    """
    One plot_main_effect for each main effect of the model, the most important first (mean absolute value of the
    centred table, or of the raw table without background), on a shared y axis so the effects can be compared.
    The features without a main effect are listed in the title (they may still be used by a pair).

    Example:
        >>> import numpy as np
        >>> import lightgbm as lgbm
        >>> X = np.random.RandomState(0).rand(200, 3)
        >>> params = {"verbosity": -1, "num_leaves": 4, "interaction_constraints": [[0], [1], [2]]}
        >>> booster = lgbm.train(params, lgbm.Dataset(X, X[:, 0] + X[:, 1]), 5)
        >>> len(plot_main_effects(IlmartDistill(booster), background=X).axes)
        2
    """
    background = None if background is None else np.atleast_2d(np.asarray(background))
    feats = [feats[0] for feats in distilled.hist if len(feats) == 1]
    if not feats:
        raise ValueError("The model has no main effect")
    feats.sort(key=lambda feat: np.abs(_table(distilled, (feat,), background)).mean(), reverse=True)

    ncols = min(ncols, len(feats))
    nrows = -(-len(feats) // ncols)
    fig, axes = plt.subplots(nrows, ncols, figsize=(4.2 * ncols, 3 * nrows), sharey=sharey, squeeze=False,
                             layout="constrained")
    for ax, feat in zip(axes.flat, feats):
        plot_main_effect(distilled, feat, background, feature_names, ax)
        if ax.get_subplotspec().colspan.start > 0:
            ax.set_ylabel("")
    for ax in axes.flat[len(feats):]:
        ax.remove()

    unused = sorted(set(range(distilled.model.num_feature())) - set(feats))
    title = "Main effects"
    if unused:
        title += "  ·  no main effect: " + ", ".join(_name(feat, feature_names) for feat in unused)
    fig.suptitle(title, x=0.01, ha="left", fontsize=11)
    return fig


def _colorbar(mesh, ax: Axes | list[Axes], centred: bool) -> None:
    # a thin bar, also when it spans many rows of plots
    bar = mesh.figure.colorbar(mesh, ax=ax, fraction=0.03, aspect=40, shrink=1 if isinstance(ax, Axes) else 0.6)
    bar.set_label("contribution to the score" + (" (centred)" if centred else ""), color=_TEXT_SECONDARY, fontsize=9)
    bar.outline.set_visible(False)
    bar.ax.tick_params(colors=_TEXT_SECONDARY, labelsize=9)


def plot_pair(distilled: IlmartDistill,
              feats: tuple[int, int],
              background: np.ndarray | None = None,
              feature_names: Sequence[str] | None = None,
              ax: Axes | None = None,
              limit: float | None = None,
              colorbar: bool = True) -> Axes:
    """
    Heatmap of the table of the pair feats: the score that it adds for each value of the two features, on a
    diverging scale from -limit to limit (default: the largest absolute value of the table). Raises KeyError if feats
    is not a pair of the model. Returns the axes; the heatmap is ax.collections[0].

    Example:
        >>> import numpy as np
        >>> import lightgbm as lgbm
        >>> X = np.random.RandomState(0).rand(200, 2)
        >>> distilled = IlmartDistill(lgbm.train({"verbosity": -1, "num_leaves": 4}, lgbm.Dataset(X, X[:, 0] * X[:, 1]), 5))
        >>> plot_pair(distilled, (0, 1), background=X).get_ylabel()
        'feature 1'
    """
    background = None if background is None else np.atleast_2d(np.asarray(background))
    j, k = feats = tuple(sorted(feats))
    if ax is None:
        _, ax = plt.subplots(figsize=(4.8, 3.8), layout="constrained")
    values = _table(distilled, feats, background)
    limit = limit or np.abs(values).max() or 1.0
    # a white gap between the cells, unless they are too many for it
    gap = {"edgecolors": "white", "linewidth": 0.5} if max(values.shape) <= 30 else {}
    mesh = ax.pcolormesh(_edges(distilled, j, background), _edges(distilled, k, background), values.T,
                         cmap=_DIVERGING, vmin=-limit, vmax=limit, **gap)
    if colorbar:
        _colorbar(mesh, ax, background is not None)
    ax.tick_params(colors=_TEXT_SECONDARY, labelsize=9)
    ax.set_xlabel(_name(j, feature_names), color=_TEXT_SECONDARY)
    ax.set_ylabel(_name(k, feature_names), color=_TEXT_SECONDARY)
    return ax


def plot_pairs(distilled: IlmartDistill,
               background: np.ndarray | None = None,
               feature_names: Sequence[str] | None = None,
               ncols: int = 3) -> Figure | None:
    """
    One plot_pair for each pair of the model, the most important first, all on the same color scale (one colorbar)
    so the pairs can be compared. None if the model has no pair.

    Example:
        >>> import numpy as np
        >>> import lightgbm as lgbm
        >>> X = np.random.RandomState(0).rand(200, 2)
        >>> booster = lgbm.train({"verbosity": -1, "num_leaves": 4}, lgbm.Dataset(X, X[:, 0]), 3)
        >>> plot_pairs(IlmartDistill(booster)) is None
        True
        >>> booster = lgbm.train({"verbosity": -1, "num_leaves": 4}, lgbm.Dataset(X, X[:, 0] * X[:, 1]), 5)
        >>> len(plot_pairs(IlmartDistill(booster), background=X).axes)  # the heatmap and the colorbar
        2
    """
    background = None if background is None else np.atleast_2d(np.asarray(background))
    pairs = [feats for feats in distilled.hist if len(feats) == 2]
    if not pairs:
        return None
    pairs.sort(key=lambda feats: np.abs(_table(distilled, feats, background)).mean(), reverse=True)

    ncols = min(ncols, len(pairs))
    nrows = -(-len(pairs) // ncols)
    limit = max(np.abs(_table(distilled, feats, background)).max() for feats in pairs) or 1.0
    fig, axes = plt.subplots(nrows, ncols, figsize=(4 * ncols + 1, 3.4 * nrows), squeeze=False, layout="constrained")
    for ax, feats in zip(axes.flat, pairs):
        plot_pair(distilled, feats, background, feature_names, ax, limit=limit, colorbar=False)
    used = axes.flat[:len(pairs)]
    for ax in axes.flat[len(pairs):]:
        ax.remove()
    _colorbar(used[0].collections[0], list(used), background is not None)
    fig.suptitle("Pairwise interactions", x=0.01, ha="left", fontsize=11)
    return fig


def plot_tables(distilled: IlmartDistill,
                background: np.ndarray | None = None,
                feature_names: Sequence[str] | None = None) -> list[Figure]:
    """
    plot_main_effects and, if the model has pairs, plot_pairs.

    Example:
        >>> import numpy as np
        >>> import lightgbm as lgbm
        >>> X = np.random.RandomState(0).rand(200, 2)
        >>> booster = lgbm.train({"verbosity": -1, "num_leaves": 4}, lgbm.Dataset(X, X[:, 0]), 3)
        >>> len(plot_tables(IlmartDistill(booster), background=X))
        1
    """
    figures = [plot_main_effects(distilled, background, feature_names)]
    pairs = plot_pairs(distilled, background, feature_names)
    if pairs is not None:
        figures.append(pairs)
    return figures
