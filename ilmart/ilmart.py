"""
ILMART: LambdaMART constrained to learn main effects first and then a limited number of pairwise interactions.
Requires the modified version of LightGBM 4.3 (lightgbm_apple_gpu.patch adds the Apple GPU fix).
"""
from __future__ import annotations

import copy
import itertools
import warnings
from collections.abc import Callable, Sequence
from pathlib import Path
from typing import TYPE_CHECKING, Any

import lightgbm as lgbm
import numpy as np

from .dataset import Dataset
from .ilmart_distill import IlmartDistill
from .utils import is_interpretable

if TYPE_CHECKING:
    from interpret.glassbox._ebm._ebm import EBMExplanation

_STRATEGIES = ("greedy", "prev", "contrib")
_DEVICES = ("cpu", "gpu")
_DEVICE_KEYS = ("device", "device_type")


def get_trees_contribution(model_to_rank: lgbm.Booster, pairs: bool = False) -> list[list[Any]]:
    """
    [features, expected contribution] of the main effects (or of the pairs), the most important first.

    Example:
        >>> import numpy as np
        >>> import lightgbm as lgbm
        >>> X = np.random.RandomState(0).rand(200, 2)
        >>> booster = lgbm.train({"verbosity": -1, "num_leaves": 4}, lgbm.Dataset(X, X[:, 0]), 3)
        >>> get_trees_contribution(booster)[0][0]
        (0,)
    """
    distilled = IlmartDistill(model_to_rank)
    distill_contrib = [[feats, value] for feats, value in distilled.expected_contribution().items() if
                       len(feats) == (2 if pairs else 1)]
    distill_contrib.sort(key=lambda x: abs(x[1]), reverse=True)
    return distill_contrib


def _gpu_error(lgbm_params: dict[str, Any]) -> str | None:
    """
    Train a one-tree model with the OpenCL tree learner and return the error message if it fails, None otherwise.

    Example:
        >>> _gpu_error({"gpu_platform_id": 0, "gpu_device_id": 0})  # doctest: +SKIP
        None
    """
    keys = ("gpu_platform_id", "gpu_device_id", "gpu_use_dp", "num_threads")
    params = {key: lgbm_params[key] for key in keys if key in lgbm_params}
    params.update(device_type="gpu", objective="regression", min_data_in_leaf=1, verbosity=-1)
    X = np.arange(64, dtype=np.float32).reshape(32, 2)
    y = np.arange(32, dtype=np.float32)
    try:
        lgbm.train(params, lgbm.Dataset(X, label=y, params=dict(params)), num_boost_round=1)
    except lgbm.basic.LightGBMError as error:
        return str(error)
    return None


def _train(params: dict[str, Any], train_set: lgbm.Dataset, num_boost_round: int,
           callbacks: Sequence[Callable] = (), **kwargs: Any) -> lgbm.Booster | None:
    """
    lgbm.train, working around a crash of the modified LightGBM: with max_interactions, a boosting round that finds no
    split adds no tree and raises IndexError. In that case the rounds completed before it are trained again (with
    the same params and callbacks) and the resulting model is returned, or None if no round was completed.

    Example:
        >>> import numpy as np
        >>> import lightgbm as lgbm
        >>> X = np.random.RandomState(0).rand(200, 2)
        >>> train_set = lgbm.Dataset(X, X[:, 0])
        >>> booster = _train({"verbosity": -1, "num_leaves": 4}, train_set, num_boost_round=3)
        >>> booster.current_iteration()
        3
    """
    state = {"rounds": 0}

    def track(env: Any) -> None:
        state.update(rounds=state["rounds"] + 1, iteration=env.iteration, booster=env.model)

    track.before_iteration = True

    try:
        return lgbm.train(params, train_set, num_boost_round=num_boost_round, callbacks=[*callbacks, track], **kwargs)
    except IndexError:
        no_new_tree = state["rounds"] > 0 and state["booster"].current_iteration() == state["iteration"]
        if not params.get("max_interactions") or not no_new_tree:
            raise
    rounds = state["rounds"] - 1
    warnings.warn(f"No further split can be found: training stopped after {rounds} boosting rounds.")
    if rounds == 0:
        return None
    # train again up to the last successful round (the number of rounds in params would take precedence)
    aliases = lgbm.basic._ConfigAliases.get("num_iterations")
    params = {key: value for key, value in params.items() if key not in aliases}
    return lgbm.train(params, train_set, num_boost_round=rounds, callbacks=list(callbacks), **kwargs)


def _fix_single_feature_constraint(params: dict[str, Any], train_set: lgbm.Dataset) -> dict[str, Any]:
    """
    Work around a bug of max_tree_interactions in the modified LightGBM: only the first k columns can be used, where k
    is the number of features not discarded by LightGBM (e.g. because constant). If this excludes a usable feature,
    express "one feature per tree" with tree_interaction_constraints instead.

    Example:
        >>> import numpy as np
        >>> import lightgbm as lgbm
        >>> X = np.column_stack([np.ones(200), np.random.RandomState(0).rand(200)])  # the constant feature is discarded
        >>> train_set = lgbm.Dataset(X, label=X[:, 1], params={"verbosity": -1})
        >>> _fix_single_feature_constraint({"max_tree_interactions": 1}, train_set)
        {'tree_interaction_constraints': [[1]]}
    """
    train_set.construct()
    usable = [i for i in range(train_set.num_feature()) if train_set.feature_num_bin(i) > 0]
    if usable and usable[-1] >= len(usable):
        params = {key: value for key, value in params.items() if key != "max_tree_interactions"}
        params["tree_interaction_constraints"] = [[i] for i in usable]
    return params


class Ilmart:
    """
    Trainer of ILMART models. `fit` learns the main effects (one feature per tree) and then continues the boosting with
    a limited number of pairs of those features. The result is a LightGBM booster that can be distilled into lookup
    tables with `get_distill`.

    Example:
        >>> from ilmart import Ilmart
        >>> model = Ilmart({"objective": "lambdarank", "verbosity": -1}, verbose=False)
        >>> model.get_model() is None
        True
        >>> model.device
        'cpu'
    """

    def __init__(self,
                 lgbm_params: dict[str, Any],
                 verbose: bool = True,
                 main_effect_model_file: str | Path | None = None,
                 feat_inter_boosting_rounds: int = 2000,
                 n_inter_effects: int = 50,
                 main_strategy: str = "greedy",
                 inter_strategy: str = "greedy",
                 device: str = "cpu") -> None:
        """
        lgbm_params: the LightGBM training parameters, without the device (see device).
        verbose: whether to print the parameters and the training log.
        main_effect_model_file: a model file whose main effects are used instead of training them.
        main_strategy, inter_strategy: how features are selected, "greedy", "prev" or "contrib".
        device: "cpu" or "gpu" (LightGBM OpenCL tree learner, with a fallback to the CPU if it is not available).
            The GPU can be selected with gpu_platform_id and gpu_device_id in lgbm_params.
        feat_inter_boosting_rounds and n_inter_effects are not used, they are kept for compatibility.

        Raises ValueError for an unknown strategy or device, or if lgbm_params sets the device.

        Example:
            >>> Ilmart({"objective": "lambdarank"}, main_strategy="random")
            Traceback (most recent call last):
            ...
            ValueError: Main strategy must be a value in ['greedy', 'prev', 'contrib']
        """
        if main_strategy not in _STRATEGIES:
            raise ValueError(f"Main strategy must be a value in {list(_STRATEGIES)}")
        if inter_strategy not in _STRATEGIES:
            raise ValueError(f"Inter strategy must be a value in {list(_STRATEGIES)}")
        if device not in _DEVICES:
            raise ValueError(f"Device must be a value in {list(_DEVICES)}")
        # the "cuda" tree learner of the modified LightGBM ignores the interaction constraints
        if any(lgbm_params.get(key, device) != device for key in _DEVICE_KEYS):
            raise ValueError("Select the device with the device argument, not in lgbm_params")
        if device == "gpu":
            error = _gpu_error(lgbm_params)
            if error is not None:
                warnings.warn(f"GPU not available, training on the CPU instead. LightGBM error: {error}",
                              RuntimeWarning, stacklevel=2)
                device = "cpu"

        self.device = device
        self.verbose = verbose
        self.lgbm_params = lgbm_params
        self.main_strategy = main_strategy
        self.inter_strategy = inter_strategy
        self.feat_inter_boosting_rounds = feat_inter_boosting_rounds
        self.n_inter_effects = n_inter_effects
        self.inter_rank = None

        # a model passed as a file is used as the main effects part
        self._model_main_effects = None
        self._model_inter = None
        # the features of the training set (not a copy), default background of the explanations
        self._background = None
        if main_effect_model_file is not None:
            self._model_main_effects = lgbm.Booster(model_file=main_effect_model_file)

    def fit(self,
            num_boosting_rounds: int,
            train: Dataset,
            vali: Dataset,
            num_interactions: int = 50,
            early_stopping_rounds: int = 100,
            feat_imp: list[int] | None = None,
            n_main_effects: int = 100,
            contrib_boosting_rounds: int = 1000) -> None:
        """
        Fit the main effects and then, if num_interactions > 0, the interaction effects. num_boosting_rounds is the
        maximum number of rounds of each of the two steps. See fit_main_effects and fit_inter_effects for the
        arguments.

        Example:
            >>> from ilmart import Ilmart
            >>> from ilmart.dataset import Dataset
            >>> train = Dataset.load("train.txt")  # doctest: +SKIP
            >>> vali = Dataset.load("vali.txt")  # doctest: +SKIP
            >>> Ilmart({"objective": "lambdarank"}).fit(1000, train, vali, num_interactions=50)  # doctest: +SKIP
        """
        self.fit_main_effects(num_boosting_rounds,
                              train,
                              vali,
                              n_main_effects=n_main_effects,
                              early_stopping_rounds=early_stopping_rounds,
                              feat_imp=feat_imp,
                              contrib_boosting_rounds=contrib_boosting_rounds)
        if num_interactions > 0:
            self.fit_inter_effects(num_boosting_rounds,
                                   train,
                                   vali,
                                   num_interactions,
                                   early_stopping_rounds=early_stopping_rounds,
                                   contrib_boosting_rounds=contrib_boosting_rounds,
                                   feat_imp=feat_imp)

    def _base_params(self) -> dict[str, Any]:
        """
        A copy of lgbm_params without the device keys, with device_type set to "gpu" if the GPU is used.

        Example:
            >>> Ilmart({"objective": "lambdarank", "device_type": "cpu"})._base_params()
            {'objective': 'lambdarank'}
        """
        params = copy.deepcopy(self.lgbm_params)
        for key in _DEVICE_KEYS:
            params.pop(key, None)
        if self.device == "gpu":
            params["device_type"] = "gpu"
        return params

    def _lgbm_datasets(self, train: Dataset, vali: Dataset) -> list[lgbm.Dataset]:
        """
        The LightGBM datasets (with query groups) of the training and validation sets. They are not constructed until
        used.

        Example:
            >>> import numpy as np
            >>> X = np.arange(8, dtype=np.float32).reshape(4, 2)
            >>> data = Dataset(X, np.array([1, 0, 2, 0], dtype=np.float32), np.array([1, 1, 2, 2]))
            >>> train_set, vali_set = Ilmart({"objective": "lambdarank"}, verbose=False)._lgbm_datasets(data, data)
            >>> train_set.get_group().tolist()
            [2, 2]
        """
        return [lgbm.Dataset(data.X, group=data.get_query_sizes(), label=data.y, free_raw_data=False,
                             params=self._base_params()) for data in (train, vali)]

    def _callbacks(self, early_stopping_rounds: int) -> list[Callable]:
        """
        Early stopping, plus the evaluation log (one line per round) if verbose.

        Example:
            >>> len(Ilmart({}, verbose=False)._callbacks(early_stopping_rounds=10))
            1
            >>> len(Ilmart({}, verbose=True)._callbacks(early_stopping_rounds=10))
            2
        """
        callbacks = [lgbm.early_stopping(early_stopping_rounds, verbose=self.verbose)]
        if self.verbose:
            callbacks.append(lgbm.log_evaluation(period=1, show_stdv=True))
        return callbacks

    def _get_main_effects_prev_params(self, feat_importances: list[int], n_main_effects: int | None = None) -> dict:
        """
        Parameters for the "prev" strategy: one feature per tree, using the first n_main_effects features of
        feat_importances.

        Example:
            >>> model = Ilmart({"objective": "lambdarank"}, verbose=False)
            >>> model._get_main_effects_prev_params([2, 0, 1], 2)["tree_interaction_constraints"]
            [[2], [0]]
        """
        params = self._base_params()
        params["tree_interaction_constraints"] = [[feat] for feat in feat_importances[:n_main_effects]]
        # an empty list would mean no constraint at all
        if not params["tree_interaction_constraints"]:
            raise ValueError("The \"prev\" strategy needs a non empty feat_imp and n_main_effects > 0")
        return params

    def _get_main_effects_greedy_params(self, n_main_effects: int = 0) -> dict[str, Any]:
        """
        Parameters for the "greedy" strategy: at most one feature per tree, and at most n_main_effects features in
        total if n_main_effects is positive (no limit otherwise).

        Example:
            >>> model = Ilmart({"objective": "lambdarank"}, verbose=False)
            >>> model._get_main_effects_greedy_params(5)
            {'objective': 'lambdarank', 'max_tree_interactions': 1, 'max_interactions': 5}
        """
        params = self._base_params()
        params["max_tree_interactions"] = 1
        if n_main_effects:
            params["max_interactions"] = n_main_effects
        return params

    def _get_main_effects_contrib_params(self,
                                         train_lgbm: lgbm.Dataset,
                                         vali_lgbm: lgbm.Dataset,
                                         n_main_effects: int,
                                         contrib_boosting_rounds: int) -> dict[str, Any]:
        """
        Parameters for the "contrib" strategy: a first set of small trees (greedy, one feature per tree) ranks the
        features by their contribution, and the n_main_effects most contributing ones are kept. Trains a model, so it
        is slow for large datasets.

        Example:
            >>> from ilmart.dataset import Dataset
            >>> import numpy as np
            >>> X = np.random.RandomState(0).rand(200, 2).astype(np.float32)
            >>> labels = np.floor(3 * X[:, 0]).astype(np.float32)  # ranking labels must be integers
            >>> data = Dataset(X, labels, np.repeat(np.arange(20), 10))
            >>> model = Ilmart({"objective": "lambdarank", "verbosity": -1}, verbose=False)
            >>> train_lgbm, vali_lgbm = model._lgbm_datasets(data, data)
            >>> params = model._get_main_effects_contrib_params(train_lgbm, vali_lgbm, 1, 5)
            >>> params["tree_interaction_constraints"]
            [[0]]
        """
        params_contrib = self._get_main_effects_greedy_params(n_main_effects)
        params_contrib["num_leaves"] = 3
        params_contrib["learning_rate"] = 0.1
        params_contrib = _fix_single_feature_constraint(params_contrib, train_lgbm)
        model_contrib = _train(params_contrib, train_lgbm, contrib_boosting_rounds, valid_sets=[vali_lgbm])

        # the features that contribute the most in these first trees
        contributions = get_trees_contribution(model_contrib, pairs=False)
        params = self._base_params()
        params["tree_interaction_constraints"] = [[feats[0]] for feats, _ in contributions[:n_main_effects]]
        if not params["tree_interaction_constraints"]:
            raise ValueError("The \"contrib\" strategy found no main effect (or n_main_effects is 0)")
        return params

    def fit_main_effects(self,
                         num_boosting_rounds: int,
                         train: Dataset,
                         vali: Dataset,
                         n_main_effects: int = 50,
                         early_stopping_rounds: int = 100,
                         feat_imp: list[int] | None = None,
                         contrib_boosting_rounds: int | None = None) -> None:
        """
        Fit a model using one feature per tree. With the "greedy" strategy n_main_effects=0 means no limit. It discards
        any interaction effect previously fitted. The "prev" strategy needs feat_imp, and the "contrib" strategy needs
        contrib_boosting_rounds.

        Example:
            >>> from ilmart import Ilmart
            >>> from ilmart.dataset import Dataset
            >>> train = Dataset.load("train.txt")  # doctest: +SKIP
            >>> vali = Dataset.load("vali.txt")  # doctest: +SKIP
            >>> model = Ilmart({"objective": "lambdarank"})  # doctest: +SKIP
            >>> model.fit_main_effects(1000, train, vali, n_main_effects=50)  # doctest: +SKIP
        """
        train_lgbm, vali_lgbm = self._lgbm_datasets(train, vali)

        if self.main_strategy == "greedy":
            params = _fix_single_feature_constraint(self._get_main_effects_greedy_params(n_main_effects), train_lgbm)
        elif self.main_strategy == "prev":
            if feat_imp is None:
                raise ValueError("You must pass the precomputed feature importance (feat_imp) to use the strategy "
                                 "\"prev\"")
            params = self._get_main_effects_prev_params(feat_imp, n_main_effects)
        else:
            if contrib_boosting_rounds is None:
                raise ValueError("You must pass contrib_boosting_rounds to use the strategy \"contrib\"")
            params = self._get_main_effects_contrib_params(train_lgbm, vali_lgbm, n_main_effects,
                                                           contrib_boosting_rounds)

        if self.verbose:
            print(params)

        self._model_main_effects = _train(params,
                                          train_lgbm,
                                          num_boosting_rounds,
                                          valid_sets=[vali_lgbm],
                                          callbacks=self._callbacks(early_stopping_rounds))
        self._model_inter = None
        self._background = train.X

    def _get_main_effects_mif(self) -> list[int]:
        """
        The features used by the main effects model, the most important first (by gain). Features with no gain are
        excluded.

        Example:
            >>> import numpy as np
            >>> import lightgbm as lgbm
            >>> X = np.random.RandomState(0).rand(200, 2)
            >>> booster = lgbm.train({"verbosity": -1, "num_leaves": 4}, lgbm.Dataset(X, X[:, 1]), 3)
            >>> model = Ilmart({"objective": "lambdarank"}, verbose=False)
            >>> model.set_model(booster)
            >>> model._get_main_effects_mif()
            [1]
        """
        importances = enumerate(self._model_main_effects.feature_importance("gain"))
        return [feat for feat, gain in sorted(importances, key=lambda x: x[1], reverse=True) if gain > 0]

    def _get_inter_effects_greedy_params(self, n_inter_effects: int = 0) -> dict[str, Any]:
        """
        Parameters for the "greedy" strategy of the interaction step: the trees may use any pair of the features of the
        main effects model, and at most n_inter_effects of them if positive (no limit otherwise).

        Example:
            >>> import numpy as np
            >>> import lightgbm as lgbm
            >>> X = np.random.RandomState(0).rand(200, 3)
            >>> booster = lgbm.train({"verbosity": -1, "num_leaves": 4}, lgbm.Dataset(X, X[:, 0] + X[:, 2]), 3)
            >>> model = Ilmart({"objective": "lambdarank"}, verbose=False)
            >>> model._model_main_effects = booster  # the main effects, set directly for the example
            >>> model._get_inter_effects_greedy_params(2)["tree_interaction_constraints"]
            [[0, 2]]
        """
        params = self._base_params()
        pairs = itertools.combinations(self._get_main_effects_mif(), 2)
        params["tree_interaction_constraints"] = [list(pair) for pair in pairs]
        if n_inter_effects:
            params["max_interactions"] = n_inter_effects
        return params

    def _get_inter_effects_prev_params(self, feat_importances: list[int], n_inter_effects: int = 0) -> dict[str, Any]:
        """
        Parameters for the "prev" strategy of the interaction step: the pairs of the most important features (in
        feat_importances order) that are used by the main effects, taking the smallest number of top features that
        gives more than n_inter_effects pairs. Raises ValueError if there are fewer than n_inter_effects pairs.

        Example:
            >>> import numpy as np
            >>> import lightgbm as lgbm
            >>> X = np.random.RandomState(0).rand(200, 3)
            >>> booster = lgbm.train({"verbosity": -1, "num_leaves": 4}, lgbm.Dataset(X, X[:, 0] + X[:, 2]), 3)
            >>> model = Ilmart({"objective": "lambdarank"}, verbose=False)
            >>> model._model_main_effects = booster  # the main effects, set directly for the example
            >>> model._get_inter_effects_prev_params([2, 0, 1], 1)["tree_interaction_constraints"]
            [[2, 0]]
        """
        used = set(self._get_main_effects_mif())
        most_important = [feat for feat in feat_importances if feat in used]
        # use the smallest number of top features giving more than n_inter_effects pairs (or all of them)
        pairs = []
        for n in range(2, len(most_important) + 1):
            pairs = list(itertools.combinations(most_important[:n], 2))
            if len(pairs) > n_inter_effects:
                break
        if not pairs or len(pairs) < n_inter_effects:
            raise ValueError(f"Too few features to compute all the {n_inter_effects} most important pairs with the "
                             f"\"prev\" strategy.")

        params = self._base_params()
        params["tree_interaction_constraints"] = [list(pair) for pair in pairs]
        if n_inter_effects:
            params["max_interactions"] = n_inter_effects
        return params

    def _get_inter_effects_contrib_params(self,
                                          train: lgbm.Dataset,
                                          n_inter_effects: int,
                                          contrib_boosting_round: int) -> dict[str, Any]:
        """
        Parameters for the "contrib" strategy of the interaction step: all the pairs of the main effects features are
        tried in a first set of small trees, and the n_inter_effects pairs with the largest contribution are kept.
        Trains a model, so it is slow for large datasets. If no pair is found, the constraints are empty.

        Example:
            >>> from ilmart.dataset import Dataset
            >>> import numpy as np
            >>> import lightgbm as lgbm
            >>> X = np.random.RandomState(0).rand(200, 3)
            >>> booster = lgbm.train({"verbosity": -1, "num_leaves": 4}, lgbm.Dataset(X, X[:, 0] + X[:, 2]), 3)
            >>> model = Ilmart({"objective": "lambdarank", "verbosity": -1}, verbose=False)
            >>> model._model_main_effects = booster  # the main effects, set directly for the example
            >>> labels = np.floor(X[:, 0] + X[:, 2]).astype(np.float32)  # ranking labels must be integers
            >>> data = Dataset(X, labels, np.repeat(np.arange(20), 10))
            >>> train_lgbm, _ = model._lgbm_datasets(data, data)
            >>> model._get_inter_effects_contrib_params(train_lgbm, 1, 5)["tree_interaction_constraints"]
            [[0, 2]]
        """
        num_features = self._model_main_effects.num_feature()
        # all the pairs of features are allowed in the first trees, the contributions select the ones to keep
        params_contrib = self._get_inter_effects_greedy_params(num_features * (num_features - 1) // 2)
        params_contrib["num_leaves"] = 3
        params_contrib["learning_rate"] = 0.1

        pairs = []
        if params_contrib["tree_interaction_constraints"]:
            if self.verbose:
                print(params_contrib)
            model = _train(params_contrib, train, contrib_boosting_round, init_model=self._model_main_effects)
            if model is not None:
                contributions = IlmartDistill(model).expected_contribution()
                pairs = sorted(((feats, value) for feats, value in contributions.items() if len(feats) > 1),
                               key=lambda x: x[1], reverse=True)

        params = self._base_params()
        params["tree_interaction_constraints"] = [list(feats) for feats, _ in pairs[:n_inter_effects]]
        return params

    def fit_inter_effects(self,
                          num_boosting_rounds: int,
                          train: Dataset,
                          vali: Dataset,
                          num_interactions: int,
                          early_stopping_rounds: int = 100,
                          contrib_boosting_rounds: int = 1000,
                          feat_imp: list[int] | None = None) -> None:
        """
        Continue the boosting of the main effects model using pairs of its features. If there is no pair to use, a
        warning is raised and the model stays made of the main effects only. Requires a fitted main effects model
        (raises Exception otherwise).

        Example:
            >>> from ilmart import Ilmart
            >>> from ilmart.dataset import Dataset
            >>> train = Dataset.load("train.txt")  # doctest: +SKIP
            >>> vali = Dataset.load("vali.txt")  # doctest: +SKIP
            >>> model = Ilmart({"objective": "lambdarank"})  # doctest: +SKIP
            >>> model.fit_main_effects(1000, train, vali)  # doctest: +SKIP
            >>> model.fit_inter_effects(1000, train, vali, num_interactions=50)  # doctest: +SKIP
        """
        self._check_fit()
        train_lgbm, vali_lgbm = self._lgbm_datasets(train, vali)

        if self.inter_strategy == "greedy":
            params = self._get_inter_effects_greedy_params(num_interactions)
        elif self.inter_strategy == "prev":
            if feat_imp is None:
                raise ValueError("You must pass the precomputed feature importance (feat_imp) to use the strategy "
                                 "\"prev\"")
            params = self._get_inter_effects_prev_params(feat_imp, num_interactions)
        else:
            if contrib_boosting_rounds is None:
                raise ValueError("You must pass contrib_boosting_rounds to use the strategy \"contrib\"")
            params = self._get_inter_effects_contrib_params(train_lgbm, num_interactions, contrib_boosting_rounds)

        # an empty list would mean no constraint at all
        if not params["tree_interaction_constraints"]:
            warnings.warn("No pair of features to use: no interaction effect has been fitted.")
            self._model_inter = None
            return

        if self.verbose:
            print(params)

        self._model_inter = _train(params,
                                   train_lgbm,
                                   num_boosting_rounds,
                                   valid_sets=[vali_lgbm],
                                   callbacks=self._callbacks(early_stopping_rounds),
                                   init_model=self._model_main_effects)
        self._background = train.X

    def _check_fit(self) -> None:
        """
        Raise Exception if the main effects model has not been fitted or set.

        Example:
            >>> Ilmart({"objective": "lambdarank"}, verbose=False)._check_fit()
            Traceback (most recent call last):
            ...
            Exception: Model not fit yet
        """
        if self._model_main_effects is None:
            raise Exception("Model not fit yet")

    def get_model(self) -> lgbm.Booster | None:
        """
        The fitted model: the one with interactions if available, otherwise the main effects model. None if the model
        has not been fitted.

        Example:
            >>> Ilmart({"objective": "lambdarank"}, verbose=False).get_model() is None
            True
        """
        if self._model_inter is not None:
            return self._model_inter
        return self._model_main_effects

    def set_model(self, model: lgbm.Booster, inter: bool = False) -> None:
        """
        Use model as the main effects model (discarding the interactions), or as the model with interactions if inter
        is True. Raises Exception if model is not interpretable.

        Example:
            >>> import numpy as np
            >>> import lightgbm as lgbm
            >>> X = np.random.RandomState(0).rand(200, 2)
            >>> booster = lgbm.train({"verbosity": -1, "num_leaves": 4}, lgbm.Dataset(X, X[:, 0]), 3)
            >>> model = Ilmart({"objective": "lambdarank"}, verbose=False)
            >>> model.set_model(booster)
            >>> model.get_model() is booster
            True
        """
        if not is_interpretable(model):
            raise Exception("The model passed is not interpretable")
        self._background = None  # its training set is not known
        if inter:
            self._model_inter = model
        else:
            self._model_main_effects = model
            self._model_inter = None

    def get_distill(self) -> IlmartDistill:
        """
        The distilled lookup tables of the fitted model (see get_model). Raises Exception if there is no model.

        Example:
            >>> import numpy as np
            >>> import lightgbm as lgbm
            >>> X = np.random.RandomState(0).rand(200, 2)
            >>> booster = lgbm.train({"verbosity": -1, "num_leaves": 4}, lgbm.Dataset(X, X[:, 0]), 3)
            >>> model = Ilmart({"objective": "lambdarank"}, verbose=False)
            >>> model.set_model(booster)
            >>> model.get_distill().predict(X[:2]).shape
            (2,)
        """
        model = self.get_model()
        if model is None:
            raise Exception("Model not fit yet")
        return IlmartDistill(model)

    def _get_background(self, background: np.ndarray | None) -> np.ndarray:
        """background, or the training set if it is None. Raises ValueError if there is no training set."""
        if background is None:
            background = self._background
        if background is None:
            raise ValueError("The model was not trained by this object: pass background, e.g. the training set")
        return background

    def explain_global(self,
                       name: str | None = None,
                       feature_names: Sequence[str] | None = None,
                       background: np.ndarray | None = None) -> EBMExplanation:
        """
        Interactive explanation of the whole model, as in the EBM of InterpretML: importance of the terms, curve of
        each main effect and heatmap of each pair. Show it with interpret.show. Requires interpret-core
        (pip install "ilmart[explain]").

        background is the reference data, by default the training set: 0 is its average document. It is required
        after set_model (raises ValueError otherwise). See ilmart.explain.

        Example:
            >>> import numpy as np
            >>> import lightgbm as lgbm
            >>> X = np.random.RandomState(0).rand(200, 2)
            >>> model = Ilmart({"objective": "lambdarank"}, verbose=False)
            >>> model.set_model(lgbm.train({"verbosity": -1, "num_leaves": 4}, lgbm.Dataset(X, X[:, 0]), 3))
            >>> model.explain_global(background=X).feature_names
            ['feature 0']
        """
        from .explain import explain_global  # interpret-core is optional
        return explain_global(self.get_distill(), self._get_background(background), feature_names, name)

    def explain_local(self,
                      X: np.ndarray,
                      y: np.ndarray | None = None,
                      name: str | None = None,
                      feature_names: Sequence[str] | None = None,
                      background: np.ndarray | None = None) -> EBMExplanation:
        """
        Interactive explanation of the score of each row of X, as in the EBM of InterpretML: the contribution of each
        term, which sum to the score together with the intercept. y, the relevance labels, is only displayed: the
        residuals listed by interpret.show have no meaning for a ranker. See explain_global for the other arguments.

        Example:
            >>> import numpy as np
            >>> import lightgbm as lgbm
            >>> X = np.random.RandomState(0).rand(200, 2)
            >>> model = Ilmart({"objective": "lambdarank"}, verbose=False)
            >>> model.set_model(lgbm.train({"verbosity": -1, "num_leaves": 4}, lgbm.Dataset(X, X[:, 0]), 3))
            >>> len(model.explain_local(X[:5], background=X).data(0)["scores"])
            1
        """
        from .explain import explain_local  # interpret-core is optional
        return explain_local(self.get_distill(), X, self._get_background(background), y, feature_names, name)
