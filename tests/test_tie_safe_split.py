"""Regression tests for timestamp-tie-safe splitting (Phase 3.1, task 1)."""

import numpy as np
import pandas as pd
import pytest

from recsys.data.schema import EVENT, ITEM, TIME, USER, VALUE
from recsys.splits import global_temporal_split, per_user_chronological_split
from recsys.splits.checks import (
    assert_no_pair_overlap, assert_per_user_strict_time_order, assert_per_user_time_order,
    count_tied_groups_split, count_tied_timestamps_global,
)
from recsys.splits.per_user import _choose_group_boundaries


def frame(rows):
    return pd.DataFrame(rows, columns=[USER, ITEM, TIME]).assign(**{VALUE: 5.0, EVENT: "rating"})


def bursty(n_users=40, seed=0):
    """Users rate in same-second bursts (like MovieLens): few distinct timestamps, many rows each."""
    rng = np.random.default_rng(seed)
    rows = []
    for u in range(n_users):
        item = 0
        t = 1000
        for _ in range(rng.integers(4, 12)):  # number of bursts
            t += int(rng.integers(1, 500))
            for _ in range(rng.integers(1, 15)):
                rows.append((u, item, t))
                item += 1
    return frame(rows)


def test_legacy_split_does_split_ties_but_tie_safe_does_not():
    df = bursty()
    legacy = per_user_chronological_split(df, tie_safe=False)
    safe = per_user_chronological_split(df, tie_safe=True)
    assert count_tied_groups_split(legacy) > 0          # the defect existed
    assert count_tied_groups_split(safe) == 0           # and is fixed
    assert_per_user_time_order(legacy)                  # legacy only guaranteed non-strict order
    assert_per_user_strict_time_order(safe)
    assert_no_pair_overlap(safe)
    assert len(safe.train) + len(safe.valid) + len(safe.test) == len(df)


def test_exact_expected_boundaries_on_a_hand_built_user():
    # one user, 10 rows, timestamps groups sizes [4,4,1,1] -> cum 4,8,9,10; targets 8 and 9 -> c1=2 (cum 8), c2=3 (cum 9)
    ts = [1] * 4 + [2] * 4 + [3] + [4]
    df = frame([(0, i, t) for i, t in enumerate(ts)])
    s = per_user_chronological_split(df, min_interactions=5)
    assert sorted(s.train[TIME].unique()) == [1, 2] and s.valid[TIME].tolist() == [3] and s.test[TIME].tolist() == [4]


def test_large_burst_is_kept_whole_and_deviation_is_documented():
    # groups [20, 1, 1]: cannot approximate 80/10/10 without cutting the burst -> train 20/22, valid 1, test 1
    df = frame([(0, i, 1) for i in range(20)] + [(0, 20, 2), (0, 21, 3)])
    s = per_user_chronological_split(df, min_interactions=5)
    assert len(s.train) == 20 and len(s.valid) == 1 and len(s.test) == 1
    assert s.meta["users_with_any_part_deviating_over_5pp"] == 1
    assert s.meta["per_user_abs_fraction_deviation_max"]["train"] == pytest.approx(20 / 22 - 0.8)


def test_users_with_too_few_distinct_timestamps_stay_in_train():
    rows = [(0, i, 5) for i in range(8)]                      # one timestamp only
    rows += [(1, i, 1 if i < 5 else 2) for i in range(10)]    # two timestamps only
    rows += [(2, i, i) for i in range(10)]                    # all distinct: normal user
    s = per_user_chronological_split(frame(rows), min_interactions=5)
    assert set(s.valid[USER]) | set(s.test[USER]) == {2}
    assert s.meta["users_train_only_fewer_than_3_distinct_timestamps"] == 2
    assert len(s.train[s.train[USER] == 0]) == 8 and len(s.train[s.train[USER] == 1]) == 10


def test_min_interactions_respected():
    s = per_user_chronological_split(frame([(0, i, i) for i in range(4)]), min_interactions=5)
    assert len(s.train) == 4 and s.meta["users_train_only_too_few_interactions"] == 1


def test_all_distinct_timestamps_gives_near_target_proportions(toy_interactions):
    df = toy_interactions.assign(**{TIME: np.arange(len(toy_interactions))})
    s = per_user_chronological_split(df)
    assert count_tied_groups_split(s) == 0
    # 15 rows per user: integer granularity alone allows up to ~3.4 pp deviation (e.g. 1 valid / 2 test rows)
    assert all(abs(a - b) < 0.04 for a, b in zip(s.meta["actual_ratios"], [0.8, 0.1, 0.1]))


def test_boundary_search_is_optimal_bruteforce():
    rng = np.random.default_rng(1)
    for _ in range(200):
        sizes = rng.integers(1, 8, size=rng.integers(3, 12))
        n, cum = sizes.sum(), np.cumsum(sizes)
        got = _choose_group_boundaries(sizes, 0.8, 0.9)
        best = min((abs(cum[a - 1] - .8 * n) + abs(cum[b - 1] - .9 * n), a, b)
                   for a in range(1, len(sizes)) for b in range(a + 1, len(sizes)))
        a, b = got
        assert abs(cum[a - 1] - .8 * n) + abs(cum[b - 1] - .9 * n) == pytest.approx(best[0])
    assert _choose_group_boundaries(np.array([3, 4]), 0.8, 0.9) is None


def test_global_split_never_shares_a_timestamp_between_partitions():
    df = bursty(80)
    g = global_temporal_split(df)
    assert count_tied_timestamps_global(g) == 0
    assert count_tied_groups_split(g) == 0   # hence no (user, timestamp) group is divided either


def test_strict_check_detects_a_tie_straddling_split():
    df = bursty()
    legacy = per_user_chronological_split(df, tie_safe=False)
    with pytest.raises(AssertionError):
        assert_per_user_strict_time_order(legacy)
