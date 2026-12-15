"""
Equivalence check between the original ilmart and the reduced one (ilmart-v2) on MSLR-WEB10K.

Both packages are named `ilmart`, so each run is a separate process that imports only one of them. The original needs
rankeval, which does not work on this machine: it is replaced by a minimal stand-in, so the data loading and the NDCG of
the original are NOT tested. Everything else of both packages is used unmodified.

Environment (conda env `ilmart`): python 3.11, numpy<2, scipy, scikit-learn, pandas, matplotlib, tqdm, nbconvert,
ipykernel, llvm-openmp, and the wheel of the modified LightGBM in ~/repository/ilmart/LightGBM/dist. On macOS the wheel
uses the OpenMP of Homebrew and crashes next to the one of conda: make lib_lightgbm.so use $CONDA_PREFIX/lib/libomp.dylib
with `install_name_tool -change`, then sign it again with `codesign -f -s -`.

GPU (conda env `ilmart-gpu`): the same packages plus cmake and boost-cpp=1.82.0, and the modified LightGBM built from the
sources, after `git apply lightgbm_apple_gpu.patch` (needed on Apple GPUs), with
    CC=clang CXX=clang++ LDFLAGS="-Wl,-rpath,$CONDA_PREFIX/lib" CMAKE_POLICY_VERSION_MINIMUM=3.5 \\
        sh ./build-python.sh install --gpu --boost-root=$CONDA_PREFIX

Run:
    python compare.py selfcheck
    python compare.py all [--rounds 20000]   # prepare the data, run every version and case; finished runs are kept
    python compare.py gpu                    # v2 on the GPU and on the CPU, in the env ilmart-gpu
Results: output/runs/<version>_<case>/, shown by results.ipynb.
"""
import argparse
import json
import pickle
import subprocess
import sys
import time
import types
from functools import partial
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
OUT = HERE / "output"
DATA = HERE.parents[1] / "data" / "datasets" / "MSLR-WEB10K"
ORIGINAL = Path.home() / "repository" / "ilmart"
# "original_bis" repeats the original: its differences from "original" are the noise floor
SOURCES = {"original": ORIGINAL / "src", "original_bis": ORIGINAL / "src", "v2": HERE.parent / "ilmart" / "src"}
# v2 on the GPU (twice, for the noise floor) and on the CPU with the same build of LightGBM, see the command "gpu"
GPU_SOURCES = {"v2_gpu": SOURCES["v2"], "v2_gpu_bis": SOURCES["v2"], "v2_cpu_gpubuild": SOURCES["v2"]}
CASES = ("greedy", "prev", "contrib", "fit_default", "fit_default_prev", "fit_stop50", "steps_stop50")
SPLITS = {"train": "train", "vali": "valid", "test": "test"}
N_MAIN = N_INTER = 50
N_DISTILL_ROWS = 2000  # the distilled predict of the original is a pure Python loop, too slow for the whole test set
TOLERANCE = 1e-6


class ArrayDataset:
    """Stand-in for rankeval's Dataset: the only parts used by the original Ilmart."""

    def __init__(self, X, y, query_ids):
        starts = np.concatenate(([0], np.flatnonzero(query_ids[1:] != query_ids[:-1]) + 1))
        self.X, self.y, self.query_offsets = X, y, np.append(starts, len(query_ids))

    def get_query_sizes(self):
        return np.ediff1d(self.query_offsets)


def install_rankeval_stub():
    def unavailable(*args, **kwargs):
        raise NotImplementedError("rankeval is replaced by a stand-in")

    for name, content in {"rankeval": {}, "rankeval.dataset": {"Dataset": ArrayDataset},
                          "rankeval.dataset.dataset": {"Dataset": ArrayDataset},
                          "rankeval.dataset.datasets_fetcher": {"load_dataset": unavailable},
                          "rankeval.metrics": {"NDCG": unavailable}}.items():
        module = types.ModuleType(name)
        module.__dict__.update(content)
        sys.modules[name] = module
        parent, _, child = name.rpartition(".")
        if parent:
            setattr(sys.modules[parent], child, module)


def import_version(version):
    """Import the ilmart package of the given version and return (Ilmart, dataset class)."""
    source = {**SOURCES, **GPU_SOURCES}[version]
    is_v2 = version.startswith("v2")
    if not is_v2:
        install_rankeval_stub()
    sys.path.insert(0, str(source))
    import ilmart
    assert Path(ilmart.__file__).is_relative_to(source), f"wrong package: {ilmart.__file__}"
    if not is_v2:
        return ilmart.Ilmart, ArrayDataset
    from ilmart.dataset import Dataset
    if version.startswith("v2_gpu"):
        return partial(ilmart.Ilmart, device="gpu"), Dataset
    return ilmart.Ilmart, Dataset


def prepare():
    """Convert the text files to npy arrays, shared by all the runs."""
    from sklearn.datasets import load_svmlight_file
    folder = OUT / "data"
    folder.mkdir(parents=True, exist_ok=True)
    for split, file_name in SPLITS.items():
        if (folder / f"{split}_q.npy").exists():
            continue
        X, y, q = load_svmlight_file(str(DATA / f"{file_name}.txt"), dtype=np.float32, zero_based=False, query_id=True,
                                     n_features=136)
        np.save(folder / f"{split}_X.npy", X.toarray())
        np.save(folder / f"{split}_y.npy", y.astype(np.float32))
        np.save(folder / f"{split}_q.npy", q)
        print(split, X.shape, "queries:", np.unique(q).size, flush=True)


def load(split):
    return [np.load(OUT / "data" / f"{split}_{part}.npy") for part in "Xyq"]


def paper_config():
    config = json.loads((ORIGINAL / "experiments/ilmart/fixed_config.json").read_text())
    params = dict(config["common_params"], num_threads=8, seed=0)  # 60 threads in the paper
    return params, config


def fit_case(Ilmart, case, train, vali, rounds):
    params, config = paper_config()
    stop = config["vali_rounds"]
    if case.startswith("fit_"):
        # fit() of the original passes early_stopping_rounds by position to fit_main_effects, where it becomes
        # n_main_effects (the early stopping of the main effects stays 100). With 100 rounds the result is the same as
        # in v2, whose default n_main_effects is 100; with any other value the two versions should differ.
        strategy = "greedy" if case == "fit_default" else "prev"
        stop = 50 if case == "fit_stop50" else stop
        model = Ilmart(params, verbose=False, main_strategy=strategy, inter_strategy=strategy)
        model.fit(rounds, train, vali, early_stopping_rounds=stop, feat_imp=config["feat_imp"]["web30k"])
        return model
    if case == "steps_stop50":  # what fit() of the original does in fit_stop50, written with explicit arguments
        model = Ilmart(params, verbose=False, main_strategy="prev", inter_strategy="prev")
        feat_imp = config["feat_imp"]["web30k"]
        model.fit_main_effects(rounds, train, vali, n_main_effects=50, early_stopping_rounds=100, feat_imp=feat_imp)
        model.fit_inter_effects(rounds, train, vali, num_interactions=50, early_stopping_rounds=50, feat_imp=feat_imp)
        return model
    model = Ilmart(params, verbose=False, main_strategy=case, inter_strategy=case)
    common = dict(early_stopping_rounds=stop, feat_imp=config["feat_imp"]["web30k"],
                  contrib_boosting_rounds=config["contrib_boosting_rounds"])
    model.fit_main_effects(rounds, train, vali, n_main_effects=N_MAIN, **common)
    model.fit_inter_effects(rounds, train, vali, num_interactions=N_INTER, **common)
    return model


def run(version, case, rounds, folder):
    Ilmart, Dataset = import_version(version)
    train, vali = Dataset(*load("train")), Dataset(*load("vali"))
    start = time.time()
    model = fit_case(Ilmart, case, train, vali, rounds)
    seconds = time.time() - start

    if version.startswith("v2_gpu"):
        assert model.device == "gpu", "the GPU is not available: the model has been trained on the CPU"

    X_test = load("test")[0]
    booster = model.get_model()
    distilled = model.get_distill()
    rows = np.sort(np.random.RandomState(0).choice(len(X_test), N_DISTILL_ROWS, replace=False))
    folder.mkdir(parents=True, exist_ok=True)
    booster.save_model(folder / "model.txt")
    np.save(folder / "pred.npy", booster.predict(X_test))
    np.save(folder / "distill_pred.npy", distilled.predict(X_test[rows]))
    with open(folder / "distill.pkl", "wb") as f:
        pickle.dump({"hist": distilled.hist, "splitting_values": distilled.splitting_values,
                     "contribution": distilled.expected_contribution()}, f)
    main = model._model_main_effects
    (folder / "info.json").write_text(json.dumps({
        "source": str({**SOURCES, **GPU_SOURCES}[version]), "device": getattr(model, "device", "cpu"), "rounds": rounds, "seconds": seconds,
        "main_trees": main.best_iteration if main.best_iteration > 0 else main.num_trees(),
        "total_trees": booster.best_iteration if booster.best_iteration > 0 else booster.num_trees(),
        "main_effects": sum(len(f) == 1 for f in distilled.hist), "pairs": sum(len(f) == 2 for f in distilled.hist),
        "features_main_model": int((main.feature_importance("gain") > 0).sum())}, indent=1))
    print(version, case, f"{seconds:.0f}s", flush=True)


def api(version):
    """Calls whose behaviour differs in the code, on small random data: the outcome, or the error, of each."""
    Ilmart, Dataset = import_version(version)
    rng = np.random.RandomState(0)
    X = rng.rand(2000, 6).astype(np.float32)
    y = np.floor(3 * X[:, 0] * X[:, 1] + X[:, 2]).astype(np.float32)
    data = Dataset(X, y, np.repeat(np.arange(100), 20))
    params = {"objective": "lambdarank", "verbosity": -1, "num_threads": 1}

    def fit_contrib():
        Ilmart(params, verbose=False, main_strategy="contrib", inter_strategy="contrib").fit(20, data, data, 5)

    def set_model():
        model = Ilmart(params, verbose=False)
        model.fit_main_effects(20, data, data)
        model.set_model(model.get_model())

    result = {}
    for name, call in {"fit() with contrib": fit_contrib, "set_model()": set_model}.items():
        try:
            call()
            result[name] = "ok"
        except Exception as error:
            result[name] = f"{type(error).__name__}: {error}"
    (OUT / "runs").mkdir(parents=True, exist_ok=True)
    (OUT / "runs" / f"{version}_api.json").write_text(json.dumps(result, indent=1))


# ---- comparison ----
def trees_text(path):
    """The trees of a saved model, without the header and the training parameters."""
    text = Path(path).read_text()
    return text[text.index("Tree=0"):text.index("end of trees")]


def ndcg(y, pred, offsets, k):
    """NDCG@k of each query (gain 2^label - 1, 1 for queries without relevant documents). Ties: document order."""
    discount = 1 / np.log2(np.arange(2, k + 2))
    gains = np.exp2(y) - 1
    res = np.ones(len(offsets) - 1)
    for i, (start, end) in enumerate(zip(offsets[:-1], offsets[1:])):
        gain = gains[start:end]
        ideal = np.sort(gain)[::-1][:k]
        if ideal[0] > 0:
            top = gain[np.argsort(-pred[start:end], kind="stable")][:k]
            res[i] = (top * discount[:top.size]).sum() / (ideal * discount[:ideal.size]).sum()
    return res


def verdict(same_trees, pred_diff, ndcg_diff, noise_pred=0.0, noise_ndcg=0.0):
    if same_trees and pred_diff == 0:
        return "identical"
    if pred_diff <= max(noise_pred, TOLERANCE) and ndcg_diff <= max(noise_ndcg, TOLERANCE):
        return "equivalent"
    return "different"


def compare_runs(a, b, test, noise=(0.0, 0.0)):
    """Differences between two run folders: trees, predictions, NDCG per query and distilled tables."""
    _, y, q = test
    offsets = ArrayDataset(None, y, q).query_offsets
    pred_a, pred_b = np.load(a / "pred.npy"), np.load(b / "pred.npy")
    per_query = {k: (ndcg(y, pred_a, offsets, k), ndcg(y, pred_b, offsets, k)) for k in (1, 5, 10)}
    res = {"same_trees": trees_text(a / "model.txt") == trees_text(b / "model.txt"),
           "max_pred_diff": float(np.abs(pred_a - pred_b).max()),
           "max_ndcg_diff": max(float(np.abs(s - t).max()) for s, t in per_query.values()),
           "queries_changed@10": int((per_query[10][0] != per_query[10][1]).sum())}
    for k, (s, t) in per_query.items():
        res[f"ndcg@{k}_a"], res[f"ndcg@{k}_b"] = float(s.mean()), float(t.mean())
    res["verdict"] = verdict(res["same_trees"], res["max_pred_diff"], res["max_ndcg_diff"], *noise)

    with open(a / "distill.pkl", "rb") as f, open(b / "distill.pkl", "rb") as g:
        da, db = pickle.load(f), pickle.load(g)
    res["same_tables_keys"] = (set(da["hist"]) == set(db["hist"])
                               and da["splitting_values"] == db["splitting_values"])
    if res["same_tables_keys"]:
        diffs = {feats: float(np.abs(h - db["hist"][feats]).max()) for feats, h in da["hist"].items()}
        res["max_table_diff"] = max(diffs.values())
        res["tables_differing"] = sum(d > TOLERANCE for d in diffs.values())
        res["max_contribution_diff"] = max(abs(da["contribution"][f] - db["contribution"][f]) for f in diffs)
    res["max_distill_pred_diff"] = float(np.abs(np.load(a / "distill_pred.npy") - np.load(b / "distill_pred.npy")).max())
    return res


def selfcheck():
    """The comparison must be able to fail."""
    assert verdict(True, 0.0, 0.0) == "identical"
    assert verdict(False, 1e-9, 0.0) == "equivalent"
    assert verdict(False, 0.1, 0.0) == "different"
    assert verdict(False, 1e-9, 0.5) == "different"
    assert verdict(False, 0.1, 0.01, noise_pred=0.2, noise_ndcg=0.02) == "equivalent"
    y, offsets = np.array([2.0, 0, 1, 0, 0]), np.array([0, 3, 5])
    assert np.allclose(ndcg(y, np.array([3.0, 1, 2, 0, 0]), offsets, 10), [1, 1])
    swapped = ndcg(y, np.array([2.0, 1, 3, 0, 0]), offsets, 10)[0]
    assert np.isclose(swapped, (1 + 3 / np.log2(3)) / (3 + 1 / np.log2(3)))
    print("selfcheck ok")


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("command", choices=["selfcheck", "prepare", "run", "api", "all", "gpu"])
    parser.add_argument("version", nargs="?", choices=[*SOURCES, *GPU_SOURCES])
    parser.add_argument("case", nargs="?", choices=CASES)
    parser.add_argument("--rounds", type=int, default=20000)  # boosting_rounds of the paper
    parser.add_argument("--out", type=Path, default=OUT / "runs")
    args = parser.parse_args()
    if args.command == "selfcheck":
        selfcheck()
    elif args.command == "prepare":
        prepare()
    elif args.command == "api":
        api(args.version)
    elif args.command == "run":
        run(args.version, args.case, args.rounds, args.out / f"{args.version}_{args.case}")
    else:
        prepare()
        if args.command == "all":
            for version in ("original", "v2"):
                subprocess.run([sys.executable, __file__, "api", version], check=True)
        for case in (CASES if args.command == "all" else CASES[:3]):
            for version in (SOURCES if args.command == "all" else GPU_SOURCES):
                if (args.out / f"{version}_{case}" / "info.json").exists():
                    continue
                subprocess.run([sys.executable, __file__, "run", version, case, "--rounds", str(args.rounds),
                                "--out", str(args.out)], check=True)


if __name__ == "__main__":
    main()
