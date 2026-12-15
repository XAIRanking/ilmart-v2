# ILMART Benchmark Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Benchmark ILMART on MQ2007, MQ2008, MSLR-WEB10K and Yahoo with one resumable Optuna search per dataset, saving train/valid/test metrics of every trial to `results/{dataset}_gridsearch.csv`, plus a notebook to plot them.

**Architecture:** A `benchmark/` package at the repo root: `metrics.py` (MRR, RBP, one-call split evaluation on top of `ilmart.metrics.NDCG`), `search.py` (search space and one trial: fit, predict, evaluate), `run.py` (CLI, one SQLite-backed Optuna study per dataset, time budget, resume, CSV export). `plots.ipynb` reads the CSVs.

**Tech Stack:** Python 3.11 (`ilmart` conda env), modified LightGBM built with the OpenCL GPU learner, Optuna (new dependency), pandas, matplotlib, pytest.

**Spec:** `docs/superpowers/specs/2026-12-15-ilmart-benchmark-design.md`

## Global Constraints
- Runs only in the `ilmart` conda env (Python 3.11, `numpy<2`); never the RuleRank env, never `RuleRank/ltr_utility`.
- No CUDA build; GPU = LightGBM OpenCL (`Ilmart(..., device="gpu")`); `max_bin` in {63, 255}.
- Data: `/Users/jacons/repository/XAIRanking/data/datasets/{MQ2007,MQ2008,MSLR-WEB10K,Yahoo}/{train,valid,test}.txt`, read with `ilmart.dataset.Dataset.load(path, n_features=...)`; `n_features` = maximum over the three splits of a dataset.
- Dataset keys and CSV names: `mq2007`, `mq2008`, `web10k`, `yahoo` -> `results/{key}_gridsearch.csv`.
- Metrics per split: NDCG@5, @10, @15 (`ilmart.metrics.NDCG`, exp gain, query without relevant docs = 1.0), MRR (relevant = `label > 0`, no cutoff, 0 if none), RBP@10 with `p=0.8`, `rel = label / max_label` (max over the three splits).
- Objective: valid NDCG@10, maximised, Optuna TPE seeded. Default budget `--hours 3.5`. Trials sequential.
- Fixed LightGBM params: `objective=lambdarank`, `eval_at=10`, 1000 boosting rounds per step, early stopping 100 on valid.
- Comments, docstrings, messages and docs in English. Commits: several small ones, no Claude co-author line.

## Review Focus
1. Query whose labels are all 0, or with fewer than k documents: NDCG 1.0, MRR 0, RBP 0, no exception (Task 1).
2. `--device gpu` silently running on the CPU (the installed LightGBM is a CPU build today): must abort before the search (Task 0 and Task 3).
3. A trial that raises (no usable feature pair, GPU error): recorded with its error, search continues (Task 3).
4. Ctrl-C during a trial: that trial is not exported, the dataset is not marked done, re-running continues (Task 3).
5. Re-running a finished dataset, or a restart when the budget is already spent: no new trial, CSV rewritten identical (Task 3).
6. A split with fewer features than another (Yahoo, sparse): all three splits get the same `n_features` (Task 3).

---

### Task 0: GPU build of LightGBM and timing (environment, no repo code)

**Files:** none modified in the repo (a short note goes in the Task 4 README section).

- [ ] **Step 1:** In a clone of `veneres/LightGBM` (branch `ilmart`, outside this repo), `pip uninstall -y lightgbm`, apply `ilmart/lightgbm_apple_gpu.patch`, and build with `--gpu` following the macOS GPU section of `README.md`.
- [ ] **Step 2:** Verify: `conda run -n ilmart python -c "from ilmart import Ilmart; print(Ilmart({'objective':'lambdarank','verbosity':-1}, verbose=False, device='gpu').device)"` prints `gpu` with no "recompile" warning.
- [ ] **Step 3:** Time one fit of `Ilmart` on `MQ2008` (`n_main_effects=50`, `num_interactions=20`, 200 rounds) with `device="cpu"` and with `device="gpu"`; write both times and whether the GPU model's valid NDCG@10 is close to the CPU one in the final report. If the GPU is slower on MQ2008, repeat on `MSLR-WEB10K` before deciding; report the result to the author, who decides whether the full run uses the GPU.

### Task 1: Metrics

**Files:**
- Create: `benchmark/__init__.py` (empty), `benchmark/metrics.py`
- Test: `benchmark/tests/test_metrics.py`

**Interfaces:**
- Produces: `mrr(data: Dataset, y_pred: np.ndarray) -> float`; `rbp(data: Dataset, y_pred: np.ndarray, p: float = 0.8, k: int = 10, max_label: float = 1.0) -> float`; `evaluate_split(data: Dataset, y_pred: np.ndarray, max_label: float) -> dict[str, float]` with keys exactly `ndcg5, ndcg10, ndcg15, mrr, rbp10`. All are means over queries; documents of a query are ranked by `np.argsort(y_pred)[::-1]`, like `NDCG._dcg`.

- [ ] **Step 1: Write the failing tests** in `benchmark/tests/test_metrics.py` (pytest functions, building `Dataset` from small arrays):
  - `test_rbp_matches_paper_example`: one query of 5 docs, labels `[1,1,0,1,0]`, scores `[5,4,3,2,1]`, `rbp(..., p=0.8, k=5)` is `approx(0.2 * (1 + 0.8 + 0.8**3))` (0.4624).
  - `test_rbp_rescales_by_max_label`: labels `[2,0]` scores `[1,0]`, `max_label=2` gives `0.2`.
  - `test_mrr_first_relevant_rank`: two queries, first relevant at rank 2 and rank 1, MRR = `0.75`.
  - `test_no_relevant_query`: labels all 0 -> `mrr == 0`, `rbp == 0`, `evaluate_split(...)["ndcg10"] == 1.0`.
  - `test_query_shorter_than_k`: a 2-doc query with `k=10` and cutoffs 5/10/15 does not raise and values lie in [0, 1].
  - `test_evaluate_split_keys`: the returned keys are exactly the five names above.
- [ ] **Step 2:** Run `python -m pytest benchmark/tests/test_metrics.py -v`; expected: FAIL (import error).
- [ ] **Step 3:** Implement the three functions in `benchmark/metrics.py`; `evaluate_split` calls `NDCG(cutoff=c).eval(data, y_pred)[0]` for c in 5, 10, 15 (reuse, do not reimplement NDCG); iterate queries with `data.query_offsets`.
- [ ] **Step 4:** Run the tests; expected: all PASS.
- [ ] **Step 5: Commit** `benchmark/` as "Add MRR, RBP and the split evaluation of the benchmark".

### Task 2: Search space and one trial

**Files:**
- Create: `benchmark/search.py`
- Test: `benchmark/tests/test_search.py`
- Modify: `ilmart/environment.yml` (add `optuna` and `pytest` under the dependencies)

**Interfaces:**
- Consumes: `evaluate_split` (Task 1).
- Produces:
  - `sample(trial: optuna.Trial, n_features: int) -> dict[str, Any]`: flat params `n_main_effects` (int, 10 to `min(100, n_features)`), `num_interactions` (int, 0-100), `main_strategy`, `inter_strategy`, `learning_rate` (log 0.01-0.3), `num_leaves` (4-64), `min_data_in_leaf` (log int 10-200), `lambda_l2` (log 1e-3-100), `feature_fraction` (0.5-1.0), `max_bin` (categorical 63, 255).
  - `train_and_eval(params: dict, train: Dataset, valid: Dataset, test: Dataset, max_label: float, device: str, seed: int) -> dict[str, Any]`: keys `{train,valid,test}_{ndcg5,ndcg10,ndcg15,mrr,rbp10}`, `n_trees_main`, `n_trees_inter`, `fit_seconds`, `device`, where `device` is `model.device` after training.
  - `check_device(device: str) -> None`: builds a tiny `Ilmart` with that device and raises `RuntimeError` if `device="gpu"` and `model.device != "gpu"`.
  - `NUM_ROUNDS = 1000` (module constant, monkeypatched by tests).

- [ ] **Step 1:** Read `fit_main_effects` and `fit_inter_effects` in `ilmart/src/ilmart/ilmart.py` to see what `main_strategy`/`inter_strategy` = `"prev"` needs. If it needs an externally supplied `feat_imp`, restrict both strategies in `sample` to `greedy` and `contrib` and update the spec's search-space line; otherwise keep all three.
- [ ] **Step 2: Write the failing tests** using a synthetic dataset (copy `_data` from `ilmart/tests/test_explain.py`, 100/30/30 queries):
  - `test_sample_in_bounds`: with `optuna.trial.FixedTrial` or a 20-trial study of `sample`, every param is within the ranges above and `n_main_effects <= n_features`.
  - `test_train_and_eval_columns`: `train_and_eval` on CPU with small params (`n_main_effects=3`, `num_interactions=2`, `learning_rate=0.1`, rounds reduced via a module constant `NUM_ROUNDS = 1000` that the test monkeypatches to 20) returns all 18 keys, metrics in [0, 1], `device == "cpu"`.
  - `test_check_device_cpu_ok`: `check_device("cpu")` returns `None`.
- [ ] **Step 3:** Run `python -m pytest benchmark/tests/test_search.py -v`; expected: FAIL.
- [ ] **Step 4:** Implement. `train_and_eval` builds `lgbm_params = {objective: lambdarank, eval_at: 10, verbosity: -1, seed: seed, learning_rate, num_leaves, min_data_in_leaf, lambda_l2, feature_fraction, max_bin}`, calls `Ilmart(lgbm_params, verbose=False, main_strategy=..., inter_strategy=..., device=device).fit(NUM_ROUNDS, train, valid, num_interactions=..., early_stopping_rounds=100, n_main_effects=...)`, predicts on the three splits with `model.get_model().predict(split.X)` and evaluates with `evaluate_split`. Tree counts: use `Ilmart` attributes if the main-effects booster is reachable without private access; otherwise record `n_trees_main` as `num_trees()` of the booster after `fit_main_effects` by splitting the call (`fit_main_effects` then `fit_inter_effects`), which is what `fit` does internally.
- [ ] **Step 5:** Run the tests; expected: PASS.
- [ ] **Step 6: Commit** (search and environment.yml as two commits).

### Task 3: Runner with resume, budget and CSV

**Files:**
- Create: `benchmark/run.py`
- Test: `benchmark/tests/test_run.py`

**Interfaces:**
- Consumes: `sample`, `train_and_eval`, `check_device` (Task 2).
- Produces:
  - `DATASETS: dict[str, str]` = `{"mq2007": "MQ2007", "mq2008": "MQ2008", "web10k": "MSLR-WEB10K", "yahoo": "Yahoo"}` (key -> folder).
  - `run_dataset(key: str, splits: tuple[Dataset, Dataset, Dataset], results_dir: Path, hours: float, device: str, seed: int) -> None`.
  - `export_csv(study: optuna.Study, key: str, path: Path) -> None`.
  - `load_splits(data_dir: Path, folder: str) -> tuple[Dataset, Dataset, Dataset]` (same `n_features` for the three).
  - `main(argv: list[str] | None = None) -> None`: `python -m benchmark.run [--datasets mq2008 ...] [--hours 3.5] [--device gpu|cpu] [--data DIR] [--results DIR] [--seed 0]`; defaults: all four datasets, `--device gpu`, `--results results`, `--data /Users/jacons/repository/XAIRanking/data/datasets`.

Behaviour (decided; the test cases below pin it):
- Study `ilmart_{key}`, storage `sqlite:///{results}/{key}.db`, `load_if_exists=True`, `TPESampler(seed=seed)`, direction maximize, objective returns `valid_ndcg10`. Each trial stores every key of `train_and_eval` plus every sampled param as `trial.user_attrs`/`params`.
- Study user attrs: `elapsed` (seconds, updated by an `optimize` callback after each trial) and `done` (bool). Remaining time = `hours*3600 - elapsed`; if `done` or remaining <= 0, no new trial. Then `export_csv` always runs and the study is marked `done`.
- `study.optimize(..., timeout=remaining, catch=(Exception,))`; the objective stores `str(error)` in user attr `error` before re-raising, so the trial is FAIL with an error and the search continues. `KeyboardInterrupt` is caught in `run_dataset`: no export, no `done`, exit non-zero; trials that are FAIL without an `error` attr are skipped by `export_csv`.
- `export_csv` columns, in order: `model` (= `ilmart`), `dataset`, `trial`, `state`, `seed`, `device`, the 10 params, the 15 split metrics (`train_*`, `valid_*`, `test_*`), `n_trees_main`, `n_trees_inter`, `fit_seconds`, `error`.
- `main` calls `check_device(device)` once before any dataset and aborts with the error message if it raises. A dataset with `done` set and an existing CSV is skipped with a log line.

- [ ] **Step 1: Write the failing tests** with synthetic data and `device="cpu"`, `results_dir=tmp_path`, `search.NUM_ROUNDS` monkeypatched to 10:
  - `test_run_creates_csv`: `run_dataset(..., hours=0.001)` ends with a CSV containing the columns above in order and one row per trial, `state` values only `COMPLETE`/`FAIL`.
  - `test_resume_adds_trials_not_restarts`: run with a tiny budget, count trials `n1`; run again with a larger `hours`; trial numbers `0..n1-1` unchanged and total > n1.
  - `test_finished_dataset_is_not_rerun`: after a run marked done, a second call adds no trial and rewrites an identical CSV.
  - `test_budget_already_spent`: with `hours=0` on an existing study, no trial is added and the CSV is still written.
  - `test_failed_trial_recorded`: monkeypatch `train_and_eval` to raise `ValueError("boom")` on the first call; the CSV has a `FAIL` row with `error == "boom"` and later trials still run.
  - `test_keyboard_interrupt_not_exported`: monkeypatch `train_and_eval` to raise `KeyboardInterrupt` on call 3; `run_dataset` raises/exit non-zero, no CSV, `done` unset; a second call (no interrupt) completes and the interrupted trial is not in the CSV.
  - `test_load_splits_same_n_features`: write three small svmlight files with 5, 4 and 5 features; all returned datasets have 5 columns.
- [ ] **Step 2:** Run `python -m pytest benchmark/tests/test_run.py -v`; expected: FAIL.
- [ ] **Step 3:** Implement `run.py` as specified. `max_label` = `max` of the three splits' `y.max()`. Use `logging` (INFO) for per-trial progress (trial number, valid NDCG@10, fit seconds, elapsed/budget).
- [ ] **Step 4:** Run the tests; expected: PASS (they must also pass with `-p no:randomly` if that plugin is present).
- [ ] **Step 5: Commit** (runner, then tests if written separately).
- [ ] **Step 6: Smoke run on real data:** `python -m benchmark.run --datasets mq2008 --hours 0.05 --device gpu`; expected: a few trials logged, `results/mq2008_gridsearch.csv` with the documented columns, `device` column `gpu`. Repeat the command: it must report the dataset as done. Stop it with Ctrl-C once during a second run, rerun, and check it continues.

### Task 4: Notebook and README note

**Files:**
- Create: `benchmark/plots.ipynb`
- Modify: `README.md` (short "Benchmark" section)

**Interfaces:** Consumes the CSV columns of Task 3.

- [ ] **Step 1:** Create the notebook (English cells) that loads every `results/*_gridsearch.csv` present (skipping missing datasets) into one DataFrame and, for `COMPLETE` rows, shows: a summary table (best trial by `valid_ndcg10` per dataset with its test metrics, trees and fit time); valid-vs-test NDCG@10 scatter per dataset; best-so-far valid NDCG@10 against trial number and against cumulative `fit_seconds`; boxplots of the five test metrics per dataset; test NDCG@10 against `num_interactions` and against `n_main_effects`; train-vs-valid NDCG@10 gap (overfitting). Use `matplotlib` only.
- [ ] **Step 2:** Run it end to end on the CSV produced in Task 3 Step 6 (`jupyter nbconvert --to notebook --execute --inplace benchmark/plots.ipynb`); expected: no error, figures rendered. Keep the executed outputs in the file, like `example/ilmart_example.ipynb`.
- [ ] **Step 3:** Add to `README.md` the commands to run the benchmark (`python -m benchmark.run ...`), where results go, how resuming works (re-run the same command; delete `results/{key}.db` and the CSV to restart a dataset), and the note that the GPU build must be verified (Task 0).
- [ ] **Step 4: Commit** the notebook and the README separately.

### Task 5: Full run (author's go-ahead needed)

- [ ] **Step 1:** After the author confirms the Task 0 timings, launch `python -m benchmark.run --hours 3.5 --device gpu` (about 14 hours in total; the author may split it by dataset with `--datasets`). Leave `results/*.db` and `results/*.csv` out of git unless the author wants them tracked (ask).
- [ ] **Step 2:** When finished, re-run the notebook on the real CSVs and report the summary table.

---

## Self-review
- Spec coverage: budget, resume (A), CSV columns, metrics, GPU check, notebook, tests and the open questions (machine, RBP rescale, Yahoo subset) each map to a task above. The `prev` strategy question is resolved in Task 2 Step 1.
- Type names used across tasks (`evaluate_split`, `train_and_eval`, `check_device`, `NUM_ROUNDS`, `DATASETS`) are defined once in the Interfaces blocks.
- Not covered on purpose: other models, other folds, parallel trials.
