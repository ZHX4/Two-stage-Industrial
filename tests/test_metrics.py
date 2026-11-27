import math

import pandas as pd
import pytest

from recsys.data.schema import ITEM, TIME, USER, VALUE
from recsys.evaluation.ground_truth import relevant_items, seen_items, warm_relevant_items
from recsys.evaluation.metrics import (
    candidate_recall, macro_candidate_recall, macro_evaluate, ndcg_at_k, recall_at_k,
)


def test_recall_hand_computed():
    assert recall_at_k([1, 2, 3, 4], {2, 4, 9}, 2) == pytest.approx(1 / 3)
    assert recall_at_k([1, 2, 3, 4], {2, 4, 9}, 4) == pytest.approx(2 / 3)


def test_ndcg_hand_computed():
    # hit at rank 2 only, one relevant item: DCG = 1/log2(3), IDCG = 1
    assert ndcg_at_k([7, 5], {5}, 2) == pytest.approx(1 / math.log2(3))
    assert ndcg_at_k([5, 7], {5}, 2) == pytest.approx(1.0)
    # perfect ranking with more relevant than k is 1.0
    assert ndcg_at_k([1, 2, 3], {1, 2, 3, 4, 5}, 3) == pytest.approx(1.0)


def test_empty_relevant_raises():
    with pytest.raises(ValueError):
        recall_at_k([1], set(), 1)


def test_bounds_and_macro_exclusion():
    truth = {1: {1}, 2: set(), 3: {5, 6}}
    r = macro_evaluate({1: [1], 3: [9, 5]}, truth, k=2)
    assert r["n_users"] == 2 and r["n_excluded_no_relevant"] == 1
    assert 0 <= r["recall"] <= 1 and 0 <= r["ndcg"] <= 1
    assert r["recall"] == pytest.approx((1 + 0.5) / 2)


def test_final_recall_never_exceeds_candidate_recall():
    """Invariant: final list is a subset of candidates under the same ground truth."""
    import random
    rng = random.Random(0)
    for _ in range(200):
        cands = rng.sample(range(100), rng.randint(5, 40))
        truth = set(rng.sample(range(100), rng.randint(1, 15)))
        final = rng.sample(cands, min(10, len(cands)))
        assert recall_at_k(final, truth, 10) <= candidate_recall(cands, truth) + 1e-12


def test_macro_candidate_recall_micro_counts():
    out = macro_candidate_recall({1: [1, 2], 2: [3]}, {1: {1, 9}, 2: {3}})
    assert out["hits"] == 2 and out["relevant_total"] == 3
    assert out["macro_recall"] == pytest.approx((0.5 + 1.0) / 2)


def test_ground_truth_threshold_and_seen():
    df = pd.DataFrame({USER: [1, 1, 2], ITEM: [10, 11, 10], VALUE: [5.0, 3.0, 4.0], TIME: [1, 2, 3]})
    assert relevant_items(df) == {1: {10}, 2: {10}}
    assert relevant_items(df, 3.0) == {1: {10, 11}, 2: {10}}
    assert seen_items(df) == {1: {10, 11}, 2: {10}}


def test_warm_filter_reports_drops():
    train = pd.DataFrame({USER: [1], ITEM: [10], VALUE: [5.0], TIME: [1]})
    ev = pd.DataFrame({USER: [1, 1, 2], ITEM: [10, 99, 10], VALUE: [5.0, 5.0, 5.0], TIME: [2, 2, 2]})
    warm, rep = warm_relevant_items(train, ev)
    assert warm == {1: {10}}
    assert rep["relevant_pairs_dropped_cold_item"] == 1 and rep["relevant_pairs_dropped_cold_user"] == 1
