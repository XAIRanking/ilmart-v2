# Equivalence check: original ilmart vs ilmart-v2 on MSLR-WEB10K

**Why:** find out whether the reduced package (`ilmart-v2/ilmart`) gives the same results as the original
(`~/repository/ilmart`).

**Goals:** one script that runs both versions, one executed notebook with a verdict per case.
**Non-goals:** tuning, reproducing the numbers of the paper, speed benchmarks, GPU, changing either package.
**Anti-goal:** declaring equivalence from similar mean NDCG values only.

## Approaches
1. **Chosen:** train both versions on the same data and compare trees, predictions, per-query NDCG and distilled tables.
2. Compare NDCG only: simpler, but different models can have almost the same mean.

## Design
- **Environment:** conda env `ilmart` (Python 3.11, numpy < 2), with the modified LightGBM built once, from a copy of
  `~/repository/ilmart/LightGBM`. Both versions use this same build.
- **rankeval:** it does not work on this machine, so the original runs with a minimal stand-in. Data loading and NDCG
  of the original are therefore NOT tested; both versions get the same arrays. The notebook must say so.
- **`comparison/compare.py`:** each version runs in its own process, because both packages are named `ilmart`.
- **Cases:** strategies `greedy`, `prev`, `contrib` (50 main effects, 50 interactions, fixed parameters of the paper),
  plus `fit()` with its defaults and with `early_stopping_rounds=50`.
  (Correction after the first runs: `fit()` of the original passes `early_stopping_rounds` by position as
  `n_main_effects`, so its effective default is 100, the same as v2. They differ only for other values.)
- **Control:** the original runs twice, to measure the noise floor.
- **`comparison/results.ipynb`:** verdict per case: *identical*, *equivalent* (differences within noise or rounding),
  or *different*, with the cause.

## Constraints
Neither package is modified. No commits. Same data, seed and number of threads for all the runs.
