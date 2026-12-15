"""
Checks of Ilmart.explain_global and Ilmart.explain_local. Run with: python tests/test_explain.py (or with pytest).
"""
import numpy as np

from ilmart import Ilmart
from ilmart.dataset import Dataset

N_FEATURES = 5
NAMES = ["alpha", "beta", "gamma", "delta", "constant"]


def _data(n_queries, seed):
    rng = np.random.RandomState(seed)
    X = rng.rand(n_queries * 10, N_FEATURES).astype(np.float32)
    X[:, 4] = 1
    latent = X[:, 0] + 3 * X[:, 1] * X[:, 2] + 0.1 * rng.randn(X.shape[0])
    y = np.digitize(latent, [1, 1.5, 2.2]).astype(np.float32)
    return Dataset(X, y, np.repeat(np.arange(n_queries), 10))


TRAIN, VALI, TEST = _data(100, 0), _data(30, 1), _data(5, 2)
PARAMS = {"objective": "lambdarank", "eval_at": 10, "verbosity": -1, "seed": 0, "num_threads": 1}


def _fit(num_interactions):
    model = Ilmart(PARAMS, verbose=False)
    if num_interactions:
        model.fit(30, TRAIN, VALI, num_interactions=num_interactions)
    else:
        model.fit_main_effects(30, TRAIN, VALI)
    return model


MODEL = _fit(3)


def _raises_value_error(function, *args, **kwargs):
    try:
        function(*args, **kwargs)
    except ValueError:
        return True
    return False


def _entries(explanation):
    return explanation.data(-1)["specific"]


def test_local_sums_to_the_score():
    booster = MODEL.get_model()
    entries = _entries(MODEL.explain_local(TEST.X, TEST.y))
    assert len(entries) == len(TEST.X)
    totals = [sum(e["scores"]) + e["extra"]["scores"][0] for e in entries]
    assert np.allclose(totals, booster.predict(TEST.X))
    assert np.allclose([e["perf"]["predicted"] for e in entries], booster.predict(TEST.X))
    assert np.allclose([e["perf"]["actual"] for e in entries], TEST.y)
    assert np.isclose(entries[0]["extra"]["scores"][0], booster.predict(TRAIN.X).mean())


def test_global_agrees_with_local():
    explanation = MODEL.explain_global()
    local_train = np.array([e["scores"] for e in _entries(MODEL.explain_local(TRAIN.X))])
    assert np.allclose(explanation.data()["scores"], np.abs(local_train).mean(axis=0))

    # reading the drawn curves and heatmaps at the values of a document gives its local contributions
    names = MODEL.explain_local(TEST.X).feature_names
    assert explanation.feature_names == names
    assert "interaction" in explanation.feature_types and "continuous" in explanation.feature_types
    local = np.array([e["scores"] for e in _entries(MODEL.explain_local(TEST.X))])
    for i, (name, entry) in enumerate(zip(names, _entries(explanation))):
        feats = [int(part.split()[1]) for part in name.split(" & ")]
        edges = [entry["names"]] if len(feats) == 1 else [entry["left_names"], entry["right_names"]]
        assert entry["scores"].shape == tuple(len(e) - 1 for e in edges)
        bins = tuple(np.searchsorted(e[1:-1], TEST.X[:, f].astype(float), side="left") for f, e in zip(feats, edges))
        assert np.allclose(entry["scores"][bins], local[:, i])


def test_every_figure_is_drawn():
    import plotly.graph_objects as go
    for explanation in (MODEL.explain_global(), MODEL.explain_local(TEST.X, TEST.y), MODEL.explain_local(TEST.X)):
        keys = list(range(len(_entries(explanation))))
        if explanation.explanation_type == "global":
            keys.append(None)
        assert len(explanation.selector) == len(_entries(explanation))
        for key in keys:
            assert isinstance(explanation.visualize(key), go.Figure)


def test_names():
    explanation = MODEL.explain_global(name="my model", feature_names=NAMES)
    assert explanation.name == "my model"
    assert "alpha" in explanation.feature_names and "beta & gamma" in explanation.feature_names
    assert MODEL.explain_local(TEST.X, feature_names=NAMES).feature_names == explanation.feature_names


def test_background():
    other = Ilmart(PARAMS, verbose=False)
    other.set_model(MODEL.get_model())
    assert _raises_value_error(other.explain_global)
    assert _raises_value_error(other.explain_local, TEST.X)
    given = other.explain_global(background=TRAIN.X)
    assert np.allclose(given.data()["scores"], MODEL.explain_global().data()["scores"])

    # a feature used by the model but constant in the background
    constant = np.tile(TRAIN.X[:1], (20, 1))
    explanation = MODEL.explain_global(background=constant)
    for key, entry in enumerate(_entries(explanation)):
        assert explanation.visualize(key) is not None
        if entry["type"] == "univariate":
            assert sum(entry["density"]["scores"]) == 20


def test_inputs():
    single = _entries(MODEL.explain_local(TEST.X[0], TEST.y[:1]))
    assert len(single) == 1
    assert np.allclose(single[0]["scores"], _entries(MODEL.explain_local(TEST.X))[0]["scores"])
    assert _raises_value_error(MODEL.explain_local, TEST.X, TEST.y[:-1])
    assert _raises_value_error(MODEL.explain_local, TEST.X[:, :-1])
    assert _raises_value_error(MODEL.explain_global, feature_names=NAMES[:-1])
    missing = TEST.X.copy()
    missing[0] = np.nan
    assert _raises_value_error(MODEL.explain_local, missing)


def test_without_pairs():
    model = _fit(0)
    assert set(model.explain_global().feature_types) == {"continuous"}
    entry = _entries(model.explain_local(TEST.X))[0]
    assert np.isclose(sum(entry["scores"]) + entry["extra"]["scores"][0], model.get_model().predict(TEST.X[:1])[0])


if __name__ == "__main__":
    for test_name, test in list(globals().items()):
        if test_name.startswith("test_"):
            test()
            print("ok", test_name)
