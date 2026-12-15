"""Checks of the search space and of one trial. Run with: python -m pytest benchmark/tests/test_search.py"""
import numpy as np
import optuna

from ilmart.dataset import Dataset
from benchmark import search

N_FEATURES = 6
METRICS = ("ndcg5", "ndcg10", "ndcg15", "mrr", "rbp10")


def make_data(n_queries, seed):
    rng = np.random.RandomState(seed)
    X = rng.rand(n_queries * 10, N_FEATURES).astype(np.float32)
    latent = X[:, 0] + 3 * X[:, 1] * X[:, 2] + 0.1 * rng.randn(X.shape[0])
    y = np.digitize(latent, [1, 1.5, 2.2]).astype(np.float32)
    return Dataset(X, y, np.repeat(np.arange(n_queries), 10))


def test_sample_in_bounds():
    seen = []

    def objective(trial):
        seen.append(search.sample(trial, N_FEATURES))
        return 0.0

    optuna.logging.set_verbosity(optuna.logging.WARNING)
    optuna.create_study().optimize(objective, n_trials=20)
    for p in seen:
        assert 2 <= p["n_main_effects"] <= N_FEATURES
        assert 0 <= p["num_interactions"] <= 100
        assert p["main_strategy"] in ("greedy", "contrib") and p["inter_strategy"] in ("greedy", "contrib")
        assert 0.01 <= p["learning_rate"] <= 0.3 and 4 <= p["num_leaves"] <= 64
        assert 10 <= p["min_data_in_leaf"] <= 200 and 1e-3 <= p["lambda_l2"] <= 100
        assert 0.5 <= p["feature_fraction"] <= 1.0 and p["max_bin"] in (63, 255)


def test_train_and_eval_columns(monkeypatch):
    monkeypatch.setattr(search, "NUM_ROUNDS", 20)
    params = dict(n_main_effects=3, num_interactions=2, main_strategy="greedy", inter_strategy="greedy",
                  learning_rate=0.1, num_leaves=8, min_data_in_leaf=10, lambda_l2=1.0, feature_fraction=1.0,
                  max_bin=63)
    out = search.train_and_eval(params, make_data(60, 0), make_data(20, 1), make_data(20, 2), 3.0, "cpu", 0)
    expected = {f"{s}_{m}" for s in ("train", "valid", "test") for m in METRICS}
    assert expected | {"n_trees_main", "n_trees_inter", "fit_seconds", "device"} == set(out)
    assert all(0 <= out[k] <= 1 for k in expected)
    assert out["device"] == "cpu" and out["n_trees_main"] > 0


def test_check_device_cpu_ok():
    assert search.check_device("cpu") is None
