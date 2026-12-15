# ilmart equivalence check: implementation plan

**Goal:** tell whether ilmart-v2 and the original ilmart give the same models on MSLR-WEB10K.
**Spec:** `docs/superpowers/specs/2026-12-15-ilmart-equivalence-design.md`
**Execution:** inline, no subagents, no commits.

## Constraints
- Neither package is modified; both use the same build of the modified LightGBM and the same input arrays.
- Fixed parameters of the paper (`experiments/ilmart/fixed_config.json`), except `num_threads` (60 in the paper).
- Anything reduced with respect to the paper (e.g. boosting rounds) is stated in the notebook.

## Review focus
- Wrong package imported (both are named `ilmart`): each run asserts the path of the imported module.
- Differences caused by multithreading: the original is run twice as a control.
- Same NDCG from different models: trees and predictions are compared, not only the metric.
- A case that fails in one version only: the error is recorded as a result, not hidden.
- A comparison that cannot fail: a self-check verifies that a perturbed model is reported as different.

## Tasks
- [x] 1. Env `ilmart` + modified LightGBM from the existing wheel (relinked to the OpenMP of conda). Check: `max_tree_interactions=1` gives one-feature trees.
- [x] 2. `comparison/compare.py`: `prepare` (text to npy), `run VERSION CASE`, `compare`, `all`, `selfcheck`.
      Check: `selfcheck` passes and a small run works for every case.
- [x] 3. Full run on WEB10K, outputs in `comparison/output/`.
- [x] 4. `comparison/results.ipynb`, executed, with the verdict per case and the cause of every difference.
