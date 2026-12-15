"""Checks of the benchmark metrics. Run with: python -m pytest benchmark/tests/test_metrics.py"""
import numpy as np
import pytest

from ilmart.dataset import Dataset
from benchmark.metrics import evaluate_split, mrr, rbp


def _data(labels, sizes):
    qids = np.repeat(np.arange(len(sizes)), sizes)
    return Dataset(np.zeros((len(qids), 1), dtype=np.float32), np.array(labels, dtype=np.float32), qids)


def test_rbp_matches_paper_example():
    data = _data([1, 1, 0, 1, 0], [5])
    assert rbp(data, np.array([5, 4, 3, 2, 1.0]), p=0.8, k=5) == pytest.approx(0.2 * (1 + 0.8 + 0.8 ** 3))


def test_rbp_rescales_by_max_label():
    data = _data([2, 0], [2])
    assert rbp(data, np.array([1.0, 0.0]), p=0.8, k=10, max_label=2) == pytest.approx(0.2)


def test_mrr_first_relevant_rank():
    data = _data([0, 1, 0, 1, 0, 0], [3, 3])
    assert mrr(data, np.array([3, 2, 1, 3, 2, 1.0])) == pytest.approx(0.75)


def test_no_relevant_query():
    data = _data([0, 0, 0], [3])
    scores = np.array([3, 2, 1.0])
    assert mrr(data, scores) == 0 and rbp(data, scores) == 0
    assert evaluate_split(data, scores, 1.0)["ndcg10"] == 1.0


def test_query_shorter_than_k():
    data = _data([1, 0], [2])
    values = evaluate_split(data, np.array([0.1, 0.9]), 1.0)
    assert all(0 <= v <= 1 for v in values.values())


def test_evaluate_split_keys():
    data = _data([1, 0], [2])
    assert list(evaluate_split(data, np.array([0.1, 0.9]), 1.0)) == ["ndcg5", "ndcg10", "ndcg15", "mrr", "rbp10"]
