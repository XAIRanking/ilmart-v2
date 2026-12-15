"""Checks of the runner: resume, budget, failures, interruption, CSV. Run with: python -m pytest benchmark/tests"""
import numpy as np
import optuna
import pandas as pd
import pytest

from benchmark import run, search
from test_search import N_FEATURES, make_data

optuna.logging.set_verbosity(optuna.logging.ERROR)
COLUMNS = (["model", "dataset", "trial", "state", "seed", "device",
            "n_main_effects", "num_interactions", "main_strategy", "inter_strategy", "learning_rate", "num_leaves",
            "min_data_in_leaf", "lambda_l2", "feature_fraction", "max_bin"]
           + [f"{s}_{m}" for s in ("train", "valid", "test") for m in ("ndcg5", "ndcg10", "ndcg15", "mrr", "rbp10")]
           + ["n_trees_main", "n_trees_inter", "fit_seconds", "error"])


@pytest.fixture(autouse=True)
def fast(monkeypatch):
    monkeypatch.setattr(search, "NUM_ROUNDS", 10)


@pytest.fixture
def splits():
    return make_data(40, 0), make_data(15, 1), make_data(15, 2)


def go(tmp_path, splits, **kw):
    args = dict(key="demo", splits=splits, results_dir=tmp_path, hours=1.0, device="cpu", seed=0)
    run.run_dataset(**{**args, **kw})
    return pd.read_csv(tmp_path / "demo_gridsearch.csv")


def test_run_creates_csv(tmp_path, splits):
    df = go(tmp_path, splits, max_trials=3)
    assert list(df.columns) == COLUMNS
    assert len(df) == 3 and set(df.state) <= {"COMPLETE", "FAIL"} and set(df.model) == {"ilmart"}


def test_resume_adds_trials_not_restarts(tmp_path, splits):
    first = go(tmp_path, splits, max_trials=2)
    second = go(tmp_path, splits, max_trials=2)
    assert list(second.trial) == [0, 1, 2, 3]
    pd.testing.assert_frame_equal(first, second.iloc[:2].reset_index(drop=True))


def test_finished_dataset_is_not_rerun(tmp_path, splits):
    first = go(tmp_path, splits, hours=0.0003)  # no max_trials: runs until the budget is spent
    second = go(tmp_path, splits, hours=0.0003)
    pd.testing.assert_frame_equal(first, second)


def test_budget_already_spent(tmp_path, splits):
    go(tmp_path, splits, max_trials=2)
    df = go(tmp_path, splits, hours=0.0)
    assert len(df) == 2


def test_failed_trial_recorded(tmp_path, splits, monkeypatch):
    real, calls = search.train_and_eval, []

    def flaky(*args, **kwargs):
        calls.append(1)
        if len(calls) == 1:
            raise ValueError("boom")
        return real(*args, **kwargs)

    monkeypatch.setattr(search, "train_and_eval", flaky)
    df = go(tmp_path, splits, max_trials=3)
    assert df.state.tolist() == ["FAIL", "COMPLETE", "COMPLETE"] and df.error[0] == "boom"


def test_keyboard_interrupt_not_exported(tmp_path, splits, monkeypatch):
    real, calls = search.train_and_eval, []

    def interrupted(*args, **kwargs):
        calls.append(1)
        if len(calls) == 3:
            raise KeyboardInterrupt
        return real(*args, **kwargs)

    monkeypatch.setattr(search, "train_and_eval", interrupted)
    with pytest.raises(KeyboardInterrupt):
        go(tmp_path, splits, max_trials=5)
    assert not (tmp_path / "demo_gridsearch.csv").exists()
    df = go(tmp_path, splits, max_trials=1)
    assert len(df) == 3 and 2 not in df.trial.tolist() and set(df.state) == {"COMPLETE"}


def test_load_splits_same_n_features(tmp_path):
    folder = tmp_path / "D"
    folder.mkdir()
    for name, width in (("train", 5), ("valid", 4), ("test", 5)):
        lines = [f"{q % 2} qid:{q // 3} " + " ".join(f"{i}:0.5" for i in range(1, width + 1)) for q in range(6)]
        (folder / f"{name}.txt").write_text("\n".join(lines) + "\n")
    assert [d.X.shape[1] for d in run.load_splits(tmp_path, "D")] == [5, 5, 5]
