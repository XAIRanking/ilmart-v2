"""Search space of ILMART and one trial: fit on train/valid, evaluate train/valid/test."""
from __future__ import annotations

import time
import warnings
from typing import Any

import optuna

from ilmart import Ilmart
from ilmart.dataset import Dataset
from .metrics import evaluate_split

NUM_ROUNDS = 1000  # boosting rounds of each of the two steps, with early stopping on valid
EARLY_STOPPING = 100
STRATEGIES = ["greedy", "contrib"]  # "prev" needs an external feature ranking


def sample(trial: optuna.Trial, n_features: int) -> dict[str, Any]:
    """Hyperparameters of one trial (ILMART and LightGBM)."""
    return {
        "n_main_effects": trial.suggest_int("n_main_effects", min(10, n_features), min(100, n_features))
        if n_features > 2 else n_features,
        "num_interactions": trial.suggest_int("num_interactions", 0, 100),
        "main_strategy": trial.suggest_categorical("main_strategy", STRATEGIES),
        "inter_strategy": trial.suggest_categorical("inter_strategy", STRATEGIES),
        "learning_rate": trial.suggest_float("learning_rate", 0.01, 0.3, log=True),
        "num_leaves": trial.suggest_int("num_leaves", 4, 64),
        "min_data_in_leaf": trial.suggest_int("min_data_in_leaf", 10, 200, log=True),
        "lambda_l2": trial.suggest_float("lambda_l2", 1e-3, 100, log=True),
        "feature_fraction": trial.suggest_float("feature_fraction", 0.5, 1.0),
        "max_bin": trial.suggest_categorical("max_bin", [63, 255]),
    }


def check_device(device: str) -> None:
    """Raise RuntimeError if the GPU is requested but Ilmart would silently train on the CPU."""
    with warnings.catch_warnings():
        warnings.simplefilter("ignore")
        actual = Ilmart({"objective": "lambdarank", "verbosity": -1}, verbose=False, device=device).device
    if actual != device:
        raise RuntimeError(f"Requested device '{device}' but ILMART would use '{actual}': "
                           f"is LightGBM built with the GPU (OpenCL) support?")


def train_and_eval(params: dict[str, Any], train: Dataset, valid: Dataset, test: Dataset, max_label: float,
                   device: str, seed: int) -> dict[str, Any]:
    """Fit ILMART with the sampled params and return the metrics of the three splits plus training info."""
    lgbm_params = {"objective": "lambdarank", "eval_at": 10, "verbosity": -1, "seed": seed,
                   **{k: params[k] for k in ("learning_rate", "num_leaves", "min_data_in_leaf", "lambda_l2",
                                              "feature_fraction", "max_bin")}}
    model = Ilmart(lgbm_params, verbose=False, main_strategy=params["main_strategy"],
                   inter_strategy=params["inter_strategy"], device=device)
    start = time.perf_counter()
    model.fit_main_effects(NUM_ROUNDS, train, valid, n_main_effects=params["n_main_effects"],
                           early_stopping_rounds=EARLY_STOPPING, contrib_boosting_rounds=1000)
    n_main = model.get_model().num_trees()
    if params["num_interactions"] > 0:
        with warnings.catch_warnings():  # "no pair of features to use" is not an error
            warnings.simplefilter("ignore")
            model.fit_inter_effects(NUM_ROUNDS, train, valid, params["num_interactions"],
                                    early_stopping_rounds=EARLY_STOPPING, contrib_boosting_rounds=1000)
    booster = model.get_model()
    out: dict[str, Any] = {"n_trees_main": n_main, "n_trees_inter": booster.num_trees() - n_main,
                           "fit_seconds": time.perf_counter() - start, "device": model.device}
    for name, split in (("train", train), ("valid", valid), ("test", test)):
        for metric, value in evaluate_split(split, booster.predict(split.X), max_label).items():
            out[f"{name}_{metric}"] = value
    return out
