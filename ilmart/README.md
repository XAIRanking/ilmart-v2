<p align="center">
    <a href="https://dl.acm.org/doi/10.1145/3477495.3531840"><img src="https://badgen.net/static/paper/SIGIR 2022/green" /></a>
    <a href="https://dl.acm.org/doi/"><img src="https://badgen.net/static/paper/TOIS 2025/green" /></a>
    <a href="http://arxiv.org/abs/2206.00473"><img src="https://badgen.net/static/arXiv/2206.00473/red" /></a>
</p>

# ILMART: Interpretable LambdaMART
This repository contains the proof of concept of ILMART, a modified version of LambdaMART to create an interpretable
learning-to-rank model.
Major details about the algorithms can be found in the related paper, see the citation section.

## Version history
- 1.0.0: First version of the framework, available at https://github.com/veneres/ilmart/releases/tag/v1.0.0 and related to the SIGIR 2022 short paper [ILMART: Interpretable Ranking with Constrained LambdaMART](https://dl.acm.org/doi/10.1145/3477495.3531840).
- 2.0.0: Second improved version, currently under peer-review.

## Installation
Tested on Linux with Python 3.11.

### 1) Environment
```bash
conda env create -f environment.yml
conda activate ilmart
```

### 2) Modified version of LightGBM
ILMART needs a [modified version of LightGBM](https://github.com/veneres/LightGBM) (branch `ilmart`), which is not the
one available on PyPI. Build it with g++-13 (the build fails with GCC 15).

```bash
git clone --recurse-submodules -b ilmart https://github.com/veneres/LightGBM.git
cd LightGBM
CC=gcc-13 CXX=g++-13 sh ./build-python.sh install
```

#### GPU build (optional)
The GPU is used through the OpenCL tree learner of LightGBM. The build also supports CPU training. It needs the OpenCL
headers and ICD loader (on Ubuntu: `opencl-headers`, `ocl-icd-opencl-dev`), the driver of the GPU and Boost (installed
by `environment.yml`; it must stay in the environment).

```bash
pip uninstall -y lightgbm  # needed if the CPU build, which has the same version number, is installed
CC=gcc-13 CXX=g++-13 sh ./build-python.sh install --gpu --boost-root=$CONDA_PREFIX \
    --opencl-include-dir=/usr/include --opencl-library=/usr/lib/x86_64-linux-gnu/libOpenCL.so
```

Do **not** use the CUDA build (`--cuda`, `device_type=cuda`): its tree learner ignores the interaction constraints, so
the models would not be interpretable.

### 3) ILMART
From the folder of this repository:

```bash
pip install -e .            # or: pip install -e ".[explain]" for the interactive explanations
```

The `explain` extra installs `interpret-core`. Do not install the full `interpret` package: it upgrades numpy to 2.x,
which the modified LightGBM does not support.

## Usage
```python
from ilmart import Ilmart
from ilmart.dataset import Dataset
from ilmart.metrics import NDCG

# files in svmlight/LETOR format, the documents of each query must be contiguous
train, vali, test = (Dataset.load(f"{split}.txt") for split in ("train", "vali", "test"))

lgbm_params = {"objective": "lambdarank", "eval_at": 10, "verbosity": -1}
model = Ilmart(lgbm_params)  # device="gpu" to train on the GPU
model.fit(1000, train, vali, num_interactions=50)

booster = model.get_model()  # a standard lightgbm.Booster
mean_ndcg, ndcg_per_query = NDCG(cutoff=10).eval(test, booster.predict(test.X))

distilled = model.get_distill()  # one table of scores for each feature or pair of features
scores = distilled.predict(test.X)
contributions = distilled.expected_contribution()
```

`lgbm_params` are the standard LightGBM
[training parameters](https://lightgbm.readthedocs.io/en/latest/Parameters.html). `fit` first learns the main effects
(trees using one feature, at most `n_main_effects=100` features) and then, continuing the boosting, at most
`num_interactions` interactions (trees using a pair of the features of the main effects). The number of boosting rounds
applies to each of the two steps. The two steps can be run separately with `fit_main_effects` (whose default
`n_main_effects` is 50) and `fit_inter_effects`. The way features are selected is set by `main_strategy` and
`inter_strategy`: `"greedy"` (default), `"prev"` (from a given list `feat_imp` of features sorted by importance) or
`"contrib"` (from their contribution in a first set of small trees).

If a file does not contain the last features, pass `n_features` to `Dataset.load`.

## Interactive explanations
`explain_global` and `explain_local` follow the interface of the
[EBM of InterpretML](https://interpret.ml/docs/index.html), which also draws the plots. They need the `explain` extra.

```python
from interpret import show

show(model.explain_global())                        # importances, curve of each feature, heatmap of each pair
show(model.explain_local(test.X[:5], test.y[:5]))   # contribution of each term to the score of each document

figure = model.explain_global().visualize(0)        # a single plotly figure (no argument: the importances)
```

- The contributions are relative to `background`, by default the training set: 0 is its average document, and the
  intercept is its mean score. For each document, contributions and intercept sum to the score. After `set_model` the
  training set is not known, so `background` must be passed.
- `feature_names` sets the names to show, one for each feature.
- Unlike in EBM there are no error bars, because there is a single model.
- `y` is only displayed. `show` also lists its difference from the score (`Resid`), which has no meaning for a ranker:
  labels and scores are not on the same scale.

For static matplotlib plots see `ilmart.plot`.

## Training on the GPU
`Ilmart(lgbm_params, device="gpu")` uses the OpenCL tree learner. If it is not available, a warning is raised and the
CPU is used; check `model.device`. The device must be selected with this argument, not with `device_type` in
`lgbm_params`. Predictions are always computed on the CPU.

- Choose the GPU with the `CUDA_VISIBLE_DEVICES` environment variable (honoured by the NVIDIA OpenCL driver), or with
  both `gpu_platform_id` and `gpu_device_id` in `lgbm_params` (LightGBM silently uses the default device if they do not
  exist). With `verbosity=1` LightGBM logs the name of the device.
- Results are close to the CPU ones but not identical. In single precision (the default) they are not deterministic:
  two runs with the same data and seed can give slightly different models. With `gpu_use_dp=True` (double precision,
  slower) the runs are repeatable and closer to the CPU.
- `max_bin` cannot exceed 255; a smaller value such as 63 can be faster but gives a different model.
- The OpenCL compiler of the driver may print harmless warnings.

## Limitations
- Missing values and categorical features are not supported by the distillation.
- In the interaction step, a tree using a single feature of a pair also counts towards `num_interactions`, so the model
  can have fewer pairs than requested.
- If no pair of features can be used, a warning is raised and the model only has main effects.
- The modified LightGBM has two bugs that `Ilmart` works around, but that affect direct calls of `lightgbm.train`:
  `max_tree_interactions` ignores the last columns when some preceding column is discarded (e.g. because constant), and
  `max_interactions` raises `IndexError` when no further split can be found.

## Reproducibility
The scripts to replicate the results of the papers are available in the
[original repository](https://github.com/veneres/ilmart).

## Citation
If you use our work, please consider to cite it with:

```
@inproceedings{10.1145/3477495.3531840,
author = {Lucchese, Claudio and Nardini, Franco Maria and Orlando, Salvatore and Perego, Raffaele and Veneri, Alberto},
title = {ILMART: Interpretable Ranking with Constrained LambdaMART},
year = {2022},
isbn = {9781450387323},
publisher = {Association for Computing Machinery},
address = {New York, NY, USA},
url = {https://doi.org/10.1145/3477495.3531840},
doi = {10.1145/3477495.3531840},
abstract = {Interpretable Learning to Rank (LtR) is an emerging field within the research area of explainable AI, aiming at developing intelligible and accurate predictive models. While most of the previous research efforts focus on creating post-hoc explanations, in this paper we investigate how to train effective and intrinsically-interpretable ranking models. Developing these models is particularly challenging and it also requires finding a trade-off between ranking quality and model complexity. State-of-the-art rankers, made of either large ensembles of trees or several neural layers, exploit in fact an unlimited number of feature interactions making them black boxes. Previous approaches on intrinsically-interpretable ranking models address this issue by avoiding interactions between features thus paying a significant performance drop with respect to full-complexity models. Conversely, ILMART, our novel and interpretable LtR solution based on LambdaMART, is able to train effective and intelligible models by exploiting a limited and controlled number of pairwise feature interactions. Exhaustive and reproducible experiments conducted on three publicly-available LtR datasets show that ILMART outperforms the current state-of-the-art solution for interpretable ranking of a large margin with a gain of nDCG of up to 8\%.},
booktitle = {Proceedings of the 45th International ACM SIGIR Conference on Research and Development in Information Retrieval},
pages = {2255–2259},
numpages = {5},
keywords = {interpretable boosting, interpretable ranking, lambdamart},
location = {<conf-loc>, <city>Madrid</city>, <country>Spain</country>, </conf-loc>},
series = {SIGIR '22}
}
```
