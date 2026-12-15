# EBM-style explanations for ILMART: `explain_global()` and `explain_local()`

**Why:** ILMART models are interpretable, but the package only has static matplotlib plots. We want the interactive
explanations of InterpretML's EBM, with the same calls and the same look.

**Goals:** `model.explain_global()` and `model.explain_local(X, y)` return explanations that work with
`interpret.show(...)` and `.visualize(key)`, as for an EBM.
**Non-goals:** views specific to ranking (e.g. comparing the documents of a query), error bars, new plotting code,
changes to training or to the results of `plot.py`.
**Anti-goal:** plots that look right but do not match the model. Contributions plus intercept must equal the score.

## Approaches
1. Convert ILMART into a fitted `ExplainableBoostingRegressor` and call its own `explain_*`. Maximum reuse, but it
   needs a conversion of the thresholds (ties go left in LightGBM, right in EBM) and many internal attributes.
2. **Chosen by the user:** write our own `explain_*`, which prepare the data and pass it to InterpretML's
   `EBMExplanation`, which draws it. No conversion and full control of the content, at the price of more code.
3. Extend `plot.py` with matplotlib: no new dependency, but static plots and no reuse of the EBM code.

## Design

### API
Two methods of `Ilmart`, thin wrappers of two functions in the new module `src/ilmart/explain.py`:

```python
model.explain_global(name=None, feature_names=None, background=None)
model.explain_local(X, y=None, name=None, feature_names=None, background=None)
```

- `background` is the reference data. By default it is the training set: `Ilmart` keeps a reference to `train.X` (no
  copy) when fitting. After `set_model` there is no training set, so `background` is required (`ValueError` otherwise).
- `feature_names` defaults to `feature 0`, `feature 1`, ..., as in `plot.py`. Pairs are named `a & b`, as in EBM.
- `interpret` is imported only when these methods are called, so the rest of the package works without it.

### Content
Both use the centred tables of `IlmartDistill.predict_contrib(X, background)`: 0 is the average document, and the
intercept is the mean score of the background.

- **Global, summary:** importance of each term = mean absolute contribution over the background (the EBM definition).
- **Global, main effect:** step curve, with the density histogram of the feature in the background below it.
- **Global, pair:** heatmap. All the terms share the same score range, as in EBM.
- **Local, one entry per row of X:** contribution of each term, value of the feature, intercept, predicted score and,
  if `y` is given, the label. The label is a relevance grade and the score is not on the same scale, so the residual
  shown by the `show()` selector has no meaning for a ranker; the docstring says so.

### Changes
- `explain.py`: new. `_edges` and `_table` move from `plot.py` to `ilmart_distill.py`, so both modules use them and
  `explain.py` does not need matplotlib.
- `ilmart.py`: the two methods and the reference to the training data.
- `pyproject.toml`: new extra `explain = ["interpret-core[plotly,dash,notebook]>=0.7.8,<0.8"]`. Also a fix: `authors`
  and `classifiers` are currently below `[project.optional-dependencies]`, so they are read as extras.
- `README.md` and `test_ilmart.ipynb`: a short example.

## Constraints
- Install `interpret-core`, not `interpret`: the latter upgrades numpy to 2.x, not supported by the modified LightGBM.
  After the installation, check that numpy is still 1.26.4 and that LightGBM still trains.
- `EBMExplanation` is an internal class of InterpretML, hence the upper bound on the version.
- Missing values are not supported (`ValueError`), as in the rest of the package.

## Check
One test file, on a small model with main effects and pairs:
- local contributions plus intercept equal `booster.predict`;
- global importances equal the mean absolute local contributions over the background;
- every entry of both explanations gives a figure with `.visualize()`;
- a model given with `set_model` raises `ValueError` without `background`.

Then the notebook is executed, and the plots are checked by eye.

## Left to the builder (defaults chosen, not discussed)
Density histograms with 30 bins (50 made the labels of EBM unreadable); terms ordered as main effects first, then pairs, by feature index.
