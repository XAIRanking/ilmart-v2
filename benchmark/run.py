"""
Hyperparameter search of ILMART on the LTR datasets, one resumable Optuna study per dataset.

    python -m benchmark.run --datasets mq2008 yahoo --hours 3.5 --device gpu

Trials are stored in RESULTS/{key}.db (../data/beachmark_results/query-split/ilmart-v2); the CSV {key}_gridsearch.csv is written when the time budget of the
dataset is spent. Run the same command again to resume; delete the .db and the CSV to restart a dataset.
"""
from __future__ import annotations

import argparse
import logging
import sys
import time
from pathlib import Path

import numpy as np
import optuna
import pandas as pd

from ilmart.dataset import Dataset
from . import search

DATASETS = {"mq2007": "MQ2007", "mq2008": "MQ2008", "web10k": "MSLR-WEB10K", "yahoo": "Yahoo"}
DEFAULT_DATA = Path(__file__).resolve().parents[2] / "data" / "datasets"
RESULTS = Path(__file__).resolve().parents[2] / "data" / "beachmark_results" / "query-split" / "ilmart-v2"
PARAMS = ["n_main_effects", "num_interactions", "main_strategy", "inter_strategy", "learning_rate", "num_leaves",
          "min_data_in_leaf", "lambda_l2", "feature_fraction", "max_bin"]
METRICS = [f"{s}_{m}" for s in ("train", "valid", "test") for m in ("ndcg5", "ndcg10", "ndcg15", "mrr", "rbp10")]
INFO = ["n_trees_main", "n_trees_inter", "fit_seconds"]
COLUMNS = ["model", "dataset", "trial", "state", "seed", "device"] + PARAMS + METRICS + INFO + ["error"]

log = logging.getLogger("benchmark")


def load_splits(data_dir: Path, folder: str) -> tuple[Dataset, Dataset, Dataset]:
    """train, valid and test of a dataset, padded with zero columns to the same number of features (sparse files)."""
    splits = [Dataset.load(Path(data_dir) / folder / f"{name}.txt", name=f"{folder}/{name}")
              for name in ("train", "valid", "test")]
    width = max(d.n_features for d in splits)
    padded = []
    for d in splits:
        X = np.pad(d.X, ((0, 0), (0, width - d.n_features)))
        padded.append(Dataset(X, d.y, np.repeat(d.query_ids, np.diff(d.query_offsets)), d.name))
    return tuple(padded)


def export_csv(study: optuna.Study, key: str, path: Path, seed: int) -> None:
    """One row per trial. FAIL trials without an error (interrupted by Ctrl-C) are left out."""
    rows = []
    for t in study.trials:
        if t.state.name not in ("COMPLETE", "FAIL") or (t.state.name == "FAIL" and "error" not in t.user_attrs):
            continue
        rows.append({"model": "ilmart", "dataset": key, "trial": t.number, "state": t.state.name, "seed": seed,
                     **t.params, **t.user_attrs})
    pd.DataFrame(rows).reindex(columns=COLUMNS).to_csv(path, index=False)


def run_dataset(key: str, splits: tuple[Dataset, Dataset, Dataset], results_dir: Path, hours: float, device: str,
                seed: int, max_trials: int | None = None) -> None:
    """
    Search until `hours` of cumulative time are spent (across restarts), or the study holds `max_trials` COMPLETE trials
    (counted over the whole study, so a resumed run does not get a new allowance).
    The CSV is always (re)written. The dataset is marked done only when the budget is spent. KeyboardInterrupt
    propagates: nothing is exported and the next call continues.
    """
    results_dir = Path(results_dir)
    results_dir.mkdir(parents=True, exist_ok=True)
    train, valid, test = splits
    max_label = float(max(d.y.max() for d in splits))
    study = optuna.create_study(study_name=f"ilmart_{key}", storage=f"sqlite:///{results_dir / (key + '.db')}",
                                load_if_exists=True, direction="maximize",
                                sampler=optuna.samplers.TPESampler(seed=seed))
    csv_path = results_dir / f"{key}_gridsearch.csv"
    budget = hours * 3600
    elapsed = study.user_attrs.get("elapsed", 0.0)

    def objective(trial: optuna.Trial) -> float:
        params = search.sample(trial, train.n_features)
        try:
            result = search.train_and_eval(params, train, valid, test, max_label, device, seed)
        except Exception as e:
            trial.set_user_attr("error", str(e))
            log.warning("%s trial %d failed: %s", key, trial.number, e)
            raise
        for name, value in result.items():
            trial.set_user_attr(name, value)
        return result["valid_ndcg10"]

    def n_complete() -> int:
        return sum(t.state == optuna.trial.TrialState.COMPLETE for t in study.trials)

    if (not study.user_attrs.get("done") and budget - elapsed > 0
            and (max_trials is None or n_complete() < max_trials)):
        start = time.perf_counter()

        def after_trial(study: optuna.Study, trial: optuna.trial.FrozenTrial) -> None:
            study.set_user_attr("elapsed", elapsed + time.perf_counter() - start)
            log.info("%s trial %d %s valid_ndcg10=%s elapsed=%.0fs/%.0fs", key, trial.number, trial.state.name,
                     trial.value, study.user_attrs["elapsed"], budget)
            if max_trials is not None and n_complete() >= max_trials:
                study.stop()

        study.optimize(objective, timeout=budget - elapsed, callbacks=[after_trial],
                       catch=(Exception,))
        elapsed = study.user_attrs.get("elapsed", elapsed)
    if max_trials is None or budget - elapsed <= 0:
        study.set_user_attr("done", True)
    export_csv(study, key, csv_path, seed)
    log.info("%s: %d trials, CSV in %s", key, len(study.trials), csv_path)


def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[1], formatter_class=argparse.RawTextHelpFormatter)
    ap.add_argument("--datasets", nargs="+", choices=list(DATASETS), default=list(DATASETS))
    ap.add_argument("--hours", type=float, default=3.5, help="time budget of each dataset (default 3.5)")
    ap.add_argument("--device", choices=["gpu", "cpu"], default="gpu")
    ap.add_argument("--data", type=Path, default=DEFAULT_DATA)
    ap.add_argument("--results", type=Path, default=RESULTS)
    ap.add_argument("--seed", type=int, default=0)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(asctime)s %(message)s")
    optuna.logging.set_verbosity(optuna.logging.WARNING)
    search.check_device(args.device)
    try:
        for key in args.datasets:
            run_dataset(key, load_splits(args.data, DATASETS[key]), args.results, args.hours, args.device, args.seed)
    except KeyboardInterrupt:
        log.warning("Interrupted: run the same command to resume.")
        sys.exit(130)


if __name__ == "__main__":
    main()
