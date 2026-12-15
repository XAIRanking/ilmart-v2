# ilmart-v2

Reduced and refactored version of [ILMART](https://github.com/veneres/ilmart) (Interpretable LambdaMART). The package
lives in [`ilmart/`](ilmart/README.md), which also documents the usage, the explanations and the GPU options. This file
explains how to install it, on the CPU or on the GPU.

ILMART needs a [modified version of LightGBM](https://github.com/veneres/LightGBM) (branch `ilmart`), which is not the
one on PyPI. The installation has three steps: the conda environment, the modified LightGBM, the package.

| Platform | CPU | GPU |
|----------|-----|-----|
| Linux    | yes | yes, OpenCL (NVIDIA, AMD, Intel) |
| macOS    | yes | yes, OpenCL on Apple GPUs, with a patch (see below) |

Do **not** use the CUDA build of LightGBM (`--cuda`): its tree learner ignores the interaction constraints, so the models
would not be interpretable.

## 1) Conda environment
```bash
conda env create -f ilmart/environment.yml    # creates the environment "ilmart" (Python 3.11)
conda activate ilmart
```
To use another name: `conda env create -n <name> -f ilmart/environment.yml`. To update it after a change of the file:
`conda env update -f ilmart/environment.yml --prune`.

The file pins `numpy<2` (the modified LightGBM does not support numpy 2) and installs `cmake`, `make` and `boost-cpp=1.82.0`
to build LightGBM. Boost is needed only by the GPU build, but keep it in the environment.

## 2) Modified LightGBM
Clone it outside of this repository:
```bash
git clone --recurse-submodules -b ilmart https://github.com/veneres/LightGBM.git
cd LightGBM
```

### CPU
Linux (the build fails with GCC 15: use g++-13):
```bash
CC=gcc-13 CXX=g++-13 sh ./build-python.sh install
```
macOS: OpenMP comes from conda, so that the library does not load a second copy (it crashes if Homebrew's is also loaded):
```bash
conda install -y llvm-openmp
CC=clang CXX=clang++ LDFLAGS="-Wl,-rpath,$CONDA_PREFIX/lib" CMAKE_POLICY_VERSION_MINIMUM=3.5 \
    sh ./build-python.sh install
```

### GPU
The GPU is used through the OpenCL tree learner. The GPU build also supports CPU training. If a CPU build is already
installed, remove it first, because it has the same version number:
```bash
pip uninstall -y lightgbm
```

Linux: it needs the OpenCL headers and the ICD loader (Ubuntu: `opencl-headers`, `ocl-icd-opencl-dev`) and the driver
of the GPU.
```bash
CC=gcc-13 CXX=g++-13 sh ./build-python.sh install --gpu --boost-root=$CONDA_PREFIX \
    --opencl-include-dir=/usr/include --opencl-library=/usr/lib/x86_64-linux-gnu/libOpenCL.so
```

macOS (Apple GPU): OpenCL is part of the system. On Apple GPUs the histograms of LightGBM are wrong with more than one
workgroup per feature, so apply the patch of this repository before building:
```bash
conda install -y llvm-openmp
git apply /path/to/ilmart-v2/ilmart/lightgbm_apple_gpu.patch
CC=clang CXX=clang++ LDFLAGS="-Wl,-rpath,$CONDA_PREFIX/lib" CMAKE_POLICY_VERSION_MINIMUM=3.5 \
    sh ./build-python.sh install --gpu --boost-root=$CONDA_PREFIX
```

## 3) ILMART
From the folder `ilmart/` of this repository:
```bash
pip install -e .                # or: pip install -e ".[explain]" for the interactive explanations
```
The `explain` extra installs `interpret-core`. Do not install the full `interpret` package: it upgrades numpy to 2.x.

## Check the installation
```bash
cd ~ && python -c "import lightgbm, ilmart; print(lightgbm.__version__)"   # 4.3.0.99; not from this folder, see below
cd /path/to/ilmart-v2 && python ilmart/tests/test_explain.py                    # needs the "explain" extra
```

Run the first command from another folder: from the root of this repository `import ilmart` finds the `ilmart/` folder
and succeeds even if the package is not installed.

The notebook [`example/ilmart_example.ipynb`](example/ilmart_example.ipynb) trains a model on synthetic data and shows
the global and local explanations (it needs the `explain` extra).

## Use the CPU or the GPU
The device is chosen when the model is created:
```python
from ilmart import Ilmart

model = Ilmart(lgbm_params)                  # CPU (default)
model = Ilmart(lgbm_params, device="gpu")    # GPU; if unavailable a warning is raised and the CPU is used
print(model.device)                          # the device actually used
```
Do not set `device_type` in `lgbm_params`. With a CPU-only build `device="gpu"` falls back to the CPU. Differences
between the two devices (precision, `max_bin <= 255`, choice of the GPU) are in the
[package README](ilmart/README.md#training-on-the-gpu).

## Benchmark
[`benchmark/`](benchmark/run.py) runs a hyperparameter search of ILMART (Optuna, TPE) on MQ2007, MQ2008, MSLR-WEB10K and
Yahoo, and stores NDCG@5/10/15, MRR and RBP@10 (p=0.8, labels divided by the maximum label) on train, valid and test for
**every** trial. The trials are ranked by valid NDCG@10. The design is in
[`docs/superpowers/specs/`](docs/superpowers/specs/2026-12-15-ilmart-benchmark-design.md).

```bash
python -m benchmark.run --datasets mq2008 --hours 0.1          # quick check
python -m benchmark.run --hours 3.5 --device gpu               # all datasets, 3.5 hours each
python -m pytest benchmark/tests                               # tests
```
- Data are read from `--data` (default `/Users/jacons/repository/XAIRanking/data/datasets/<dataset>/{train,valid,test}.txt`).
- Output in `results/`: `{dataset}_gridsearch.csv` (one row per trial: parameters, metrics, number of trees, fit time,
  device, error) and `{dataset}.db` (Optuna storage).
- **Stop and resume:** stop with Ctrl-C and run the same command again. Finished trials and the time already spent are kept
  (the budget is cumulative); a dataset whose budget is spent is not run again. The trial running when you stop is
  discarded. To restart a dataset, delete its `.db` and CSV.
- `--device gpu` aborts if LightGBM was not built with the GPU learner (it would silently use the CPU).
- Results are explored in [`benchmark/plots.ipynb`](benchmark/plots.ipynb) (set `RESULTS` to the results folder if it is
  not `../results`).
