# ILMART explain_global / explain_local Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:executing-plans to implement this plan task-by-task.

**Goal:** `Ilmart.explain_global()` and `Ilmart.explain_local()`, drawn by InterpretML's `EBMExplanation`.

**Architecture:** `explain.py` turns the centred tables of `IlmartDistill` into the dictionaries that `EBMExplanation`
draws. `Ilmart` only adds two thin methods and keeps a reference to the training data as the default background.

**Tech Stack:** Python 3.11, numpy<2, modified LightGBM 4.3, interpret-core 0.7.8 (plotly, dash, notebook).

**Spec:** `docs/superpowers/specs/2026-12-15-ilmart-explain-design.md`

## Global Constraints
- Install `interpret-core[plotly,dash,notebook]>=0.7.8,<0.8`, never `interpret`; numpy must remain 1.26.4.
- `interpret` is imported only inside `explain.py`, and `explain.py` only when the methods are called.
- Code and files in English. No commits: the git index holds an unrelated pending move by the user.
- Python: `/opt/anaconda3/envs/ilmart/bin/python`, from `ilmart-v2/ilmart`, with `PYTHONPATH=src`.

## Review Focus
- One document as a 1-D array: `explain_local` treats it as one row.
- `y` or `feature_names` of the wrong length: `ValueError`, not a truncated or mislabelled plot.
- Missing values in `X`: `ValueError`, as in `predict`.
- A model without pairs: both explanations work.
- A feature that is constant in the background: the curve and its density are still drawn.

### Task 1: Environment and packaging
**Files:** Modify `ilmart/pyproject.toml`
- [ ] Move `authors` and `classifiers` into `[project]`; add the extra `explain`.
- [ ] Install the extra in the conda env `ilmart`. Expected: numpy 1.26.4, `pip check` reports nothing new, LightGBM trains.

### Task 2: Explanations
**Files:** Create `ilmart/src/ilmart/explain.py`, `ilmart/tests/test_explain.py`; modify `ilmart_distill.py`,
`plot.py`, `ilmart.py`

**Interfaces (produced):**
- `ilmart_distill.py`: `_edges(distilled, feat, background) -> np.ndarray`, `_table(distilled, feats, background) -> np.ndarray` (moved from `plot.py`, unchanged)
- `explain.py`: `explain_global(distilled, background, feature_names=None, name=None) -> EBMExplanation`,
  `explain_local(distilled, X, background, y=None, feature_names=None, name=None) -> EBMExplanation`
- `Ilmart.explain_global(name=None, feature_names=None, background=None)`,
  `Ilmart.explain_local(X, y=None, name=None, feature_names=None, background=None)`

- [ ] Write the test (plain asserts, runnable as a script: pytest is not in the env). It fits a small `Ilmart` with
  main effects and a pair, and checks: local scores + intercept = `booster.predict`; intercept = mean prediction of
  the background; global importances = mean absolute local scores over the background; global tables looked up at the
  bins of `X` = local scores; every key of both explanations gives a figure; `set_model` without `background` raises
  `ValueError`; every line of Review Focus.
- [ ] Run it. Expected: fails because `explain_global` does not exist.
- [ ] Implement. Terms: main effects, then pairs, by feature index. Density: `np.histogram` with 50 bins.
- [ ] Run the test and the doctests of the touched modules. Expected: all pass.

### Task 3: Documentation and visual check
**Files:** Modify `ilmart/README.md`, `ilmart/test_ilmart.ipynb`
- [ ] README: how to install the extra (and why not `interpret`), usage, meaning of `background`, limit on the residual.
- [ ] Notebook: a section with `show(explain_global())` and `show(explain_local(...))`; execute all of it without errors.
- [ ] Render one figure of each type to an image and look at it.
