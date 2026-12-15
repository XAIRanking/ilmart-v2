# ILMART benchmark: design

Status: draft for approval. Nothing is implemented; the next step is the implementation plan.

## Intent
The author is comparing their own ranking algorithm (RuleTreeRank and its future optimised versions) with competitors
(LambdaMART, ListNet, ListMLE, RankGAM, ...) on several datasets. ILMART is one competitor. This benchmark covers
**only ILMART**, on MQ2007, MQ2008, MSLR-WEB10K and Yahoo. For each dataset it runs a hyperparameter search and stores
the metrics of **every** configuration on train, valid and test, so that later studies (and the comparison with the
other models) can be done from the files without re-running anything.

## Goals
- One Optuna search per dataset, with a time budget (default 3.5 hours, `--hours`).
- Per trial: parameters plus NDCG@5/10/15, MRR, RBP@10 on train, valid and test.
- Output `results/{dataset}_gridsearch.csv` (one row per trial). Names: `mq2007`, `mq2008`, `web10k`, `yahoo`.
- A run can be stopped at any time and resumed later. Datasets already finished are skipped; an interrupted dataset
  continues from the trials already done and from the time already spent.
- Training on the GPU (`--device gpu`, LightGBM OpenCL), falling back to the CPU like `Ilmart` does.
- A notebook that plots the results from the CSV files.

## Non-goals
- Other models (RTR, LambdaMART, ListNet, ListMLE, RankGAM). Later; the CSV columns are chosen so they can follow the
  same format, with a `model` column fixed to `ilmart` for now.
- Cross-validation or the other folds of the datasets: the given train/valid/test files are used as they are.
- Evaluating explanation quality or interpretability metrics.
- Multi-GPU or parallel trials: one GPU, trials run sequentially.

## Constraints
- Runs in this repository with the `ilmart` conda environment (Python 3.11, `numpy<2`, modified LightGBM). The
  RuleRank environment is incompatible and is not used.
- No CUDA build: its tree learner ignores the interaction constraints (see README). GPU means OpenCL.
- `max_bin` <= 255 on the GPU. GPU single-precision runs are not deterministic: the CSV records the device and seed.
- ILMART does not support missing values or categorical features. Yahoo files are sparse svmlight: missing entries
  are read as 0, and `n_features` must be passed to `Dataset.load` (last features may be absent in a split).
- Data: `/Users/jacons/repository/XAIRanking/data/datasets/{MQ2007,MQ2008,MSLR-WEB10K,Yahoo}/{train,valid,test}.txt`
  (svmlight, queries contiguous). Passed with `--data`. They are read with `ilmart.dataset.Dataset.load`; the loaders of
  `RuleRank/ltr_utility` are **not** used (they need a different environment, and `Dataset.load` reads the same
  files). *Builder's call: confirm with a quick check that train/valid/test of each dataset load and have equal
  feature counts.*

## Approaches considered (resume strategy)
- **A. One Optuna study per dataset in SQLite storage (chosen).** Each trial is saved when it ends in
  `results/{dataset}.db`. On restart the study is reloaded; the elapsed time is stored in the study and counted
  against the budget. Trade-off: one extra file per dataset, but an interruption costs at most the running trial.
- B. Restart an interrupted dataset from scratch. Simplest, but a stop at hour 3 on Yahoo loses 3 hours.
- C. Append to the CSV only and re-inject trials into a new study on restart. More fragile than A, no benefit.

The author chose A.

## Design
Files (all new, small):
- `benchmark/metrics.py`: `mrr(...)` and `rbp(...)`, next to the existing `ilmart.metrics.NDCG` (reused, exp gain, query
  without relevant documents = 1.0). Per query: MRR = 1/rank of the first document with `label > 0`, else 0;
  RBP@k = (1-p) * sum_{j<=k} p^(j-1) * rel_j with p = 0.8, k = 10, rel = label / max label of the dataset (so that
  RBP is in [0, 1], as in Moffat & Zobel; see open questions). Means over queries. A shared function evaluates one split and returns the
  nine values (NDCG@5/10/15, MRR, RBP).
- `benchmark/run.py`: command line `python -m benchmark.run [--datasets ...] [--hours 3.5] [--device gpu|cpu]
  [--data DIR] [--results DIR] [--seed 0]`.
- `benchmark/plots.ipynb`: reads `results/*_gridsearch.csv`.
- `results/`: `{dataset}.db` (Optuna storage, working file) and `{dataset}_gridsearch.csv` (deliverable).

Search space (Optuna TPE sampler, seeded; objective = **valid NDCG@10**, maximised):
- ILMART: `n_main_effects` (int, e.g. 10-100 capped at the number of features), `num_interactions` (0-100),
  `main_strategy` and `inter_strategy` in {greedy, contrib} (`prev` needs an external feature ranking, so it is excluded).
- LightGBM: `learning_rate` (log, 0.01-0.3), `num_leaves` (4-64), `min_data_in_leaf` (log, 10-200),
  `lambda_l2` (log, 1e-3-100), `feature_fraction` (0.5-1.0), `max_bin` (63 or 255).
- Fixed: `objective=lambdarank`, `num_boosting_rounds` = 1000 per step with early stopping 100 on valid, `eval_at=10`.
- The ranges are a starting point; the builder may adjust them per dataset size (MQ2008 is tiny, WEB10K is large).

Flow of `run.py`, per dataset:
1. If `{dataset}_gridsearch.csv` exists and the study is marked `done`: skip.
2. Load the three splits; open/create the study (`load_if_exists=True`).
3. `study.optimize` with `timeout = budget - elapsed`. Each trial: sample, fit `Ilmart`, predict train/valid/test on
   the CPU, compute metrics, store every metric and `n_trees_main`, `n_trees_inter`, `fit_seconds`, `device`, `seed`
   as trial user attributes.
4. Failed trials (e.g. no pair of features usable, GPU error) are recorded with state FAIL and the error string and
   do not stop the search.
5. When the budget is spent: write the CSV from all trials (parameters + the 3 x 5 metrics + attributes + state),
   mark the study `done`. The elapsed time is updated after each trial, so it survives a kill (Ctrl-C or a signal
   stops after the running trial; a hard kill loses only that trial).

CSV columns: `model, dataset, trial, state, seed, device, <all parameters>, {train,valid,test}_{ndcg5,ndcg10,ndcg15,
mrr,rbp10}, n_trees_main, n_trees_inter, fit_seconds, error`.

Notebook: per dataset, valid-vs-test scatter, best-so-far curve against time/trial, metric distributions, parameter
importance of the best trials, a summary table of the best configuration (selected on valid) with its test metrics.

## Testing
A small test on synthetic data (the example notebook already has a generator) that: checks MRR and RBP on a case
computed by hand (the p=0.8 example gives 0.462), runs a 2-trial study on CPU, kills and resumes it, and checks the
CSV has the expected columns and one row per trial.

## Open questions / calls to confirm
- RBP: relevance used as raw label (WEB10K and Yahoo have 0-4). Alternative: `rel = label / max_label` so that RBP is in
  [0, 1]. *My call: rescale by the dataset's maximum label; the CSV documents it.* To be confirmed.
- Machine (decided by the author): **this Mac, on the Apple GPU** (OpenCL). Checked on 2026-12-15: the LightGBM
  installed in the `ilmart` environment (4.3.0.99) is a **CPU build**: `Ilmart(device="gpu")` falls back to the CPU
  ("recompile with -DUSE_GPU=1"). Step 0 of the plan is therefore to rebuild LightGBM with `--gpu` and
  `ilmart/lightgbm_apple_gpu.patch` (README, "GPU" section), then check `model.device == "gpu"`.
  Apple GPU: `max_bin` <= 255, single precision (non-deterministic). A large part of the time on Yahoo/WEB10K may
  still be spent on the CPU (prediction, feature selection), so the first dataset run must report how much the GPU
  actually helps (a short GPU vs CPU timing on MQ2008 is part of step 0).
- Yahoo in this folder has 34,815 training rows, i.e. it is a subset of the original Yahoo set; this is the data used.
