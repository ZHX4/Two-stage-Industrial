import pandas as pd
import pytest

from recsys.data.schema import ITEM, TIME, USER
from recsys.preprocessing.mappings import UNKNOWN, IdMapper
from recsys.splits import global_temporal_split, per_user_chronological_split
from recsys.splits.checks import (
    assert_global_time_order, assert_mapper_train_only, assert_no_pair_overlap,
    assert_per_user_time_order, cold_start_report, validate_candidate_lists,
)


def test_global_split_partitions_and_order(toy_interactions):
    s = global_temporal_split(toy_interactions)
    assert len(s.train) + len(s.valid) + len(s.test) == len(toy_interactions)
    assert_no_pair_overlap(s)
    assert_global_time_order(s)
    assert abs(s.meta["actual_ratios"][0] - 0.8) < 0.02


def test_global_split_ties_go_to_later_partition():
    df = pd.DataFrame({USER: range(10), ITEM: range(10), "event_type": "rating", "value": 5.0,
                       TIME: [1, 1, 1, 1, 2, 2, 2, 3, 3, 4]})
    s = global_temporal_split(df, (0.5, 0.2, 0.3))
    assert_global_time_order(s)  # no timestamp shared across partitions


def test_global_split_bad_ratios_and_degenerate(toy_interactions):
    with pytest.raises(ValueError):
        global_temporal_split(toy_interactions, (0.5, 0.5, 0.5))
    same = toy_interactions.assign(**{TIME: 1})
    with pytest.raises(ValueError):
        global_temporal_split(same)


def test_global_split_detects_injected_leak(toy_interactions):
    s = global_temporal_split(toy_interactions)
    leaked = s.test.iloc[:1].copy()
    s.train = pd.concat([s.train, leaked])
    with pytest.raises(AssertionError):
        assert_no_pair_overlap(s)
    with pytest.raises(AssertionError):
        assert_global_time_order(s)


def test_per_user_split(toy_interactions):
    s = per_user_chronological_split(toy_interactions)
    assert len(s.train) + len(s.valid) + len(s.test) == len(toy_interactions)
    assert_no_pair_overlap(s)
    assert_per_user_time_order(s)
    # each of the 200 users (15 rows) gets round(1.5)=2 valid and 2 test rows
    assert s.test.groupby(USER).size().eq(2).all()


def test_per_user_short_history_stays_in_train():
    df = pd.DataFrame({USER: [1, 1, 1, 2, 2, 2, 2, 2, 2, 2], ITEM: range(10), "event_type": "rating",
                       "value": 4.0, TIME: range(10)})
    s = per_user_chronological_split(df, min_interactions=5)
    assert 1 not in set(s.valid[USER]) | set(s.test[USER])
    assert 2 in set(s.test[USER])


def test_mapper_train_only_and_cold(toy_interactions):
    s = global_temporal_split(toy_interactions)
    m = IdMapper(s.train[ITEM])
    assert_mapper_train_only(m, s.train, ITEM)
    assert m.transform([m.raw[0], -999]).tolist() == [0, UNKNOWN]
    with pytest.raises(KeyError):
        m.transform([-999], strict=True)
    assert m.inverse(m.transform(m.raw[:3])) == m.raw[:3].tolist()
    bad = IdMapper(toy_interactions[ITEM])
    if set(bad.raw.tolist()) != set(s.train[ITEM]):
        with pytest.raises(AssertionError):
            assert_mapper_train_only(bad, s.train, ITEM)


def test_mapper_roundtrip_save(tmp_path):
    m = IdMapper([5, 3, 9, 3])
    m.save(tmp_path / "m.json")
    assert IdMapper.load(tmp_path / "m.json").raw.tolist() == [3, 5, 9]


def test_cold_start_report(toy_interactions):
    s = global_temporal_split(toy_interactions)
    r = cold_start_report(s.train.iloc[:50], s.test)
    assert r["eval_rows"] == len(s.test) and r["cold_users"] > 0


def test_validate_candidate_lists():
    seen = {1: {1, 2}}
    ok = validate_candidate_lists({1: [3, 4, 5]}, seen, 1, 5, catalogue={1, 2, 3, 4, 5})
    assert ok["short_lists"] == 0
    with pytest.raises(AssertionError):
        validate_candidate_lists({1: [3, 3]}, seen, 1, 5)
    with pytest.raises(AssertionError):
        validate_candidate_lists({1: [2, 3]}, seen, 1, 5)
    with pytest.raises(AssertionError):
        validate_candidate_lists({1: list(range(3, 9))}, seen, 1, 5)
    with pytest.raises(AssertionError):  # short list while eligible items remain
        validate_candidate_lists({1: [3]}, seen, 5, 10, catalogue={1, 2, 3, 4, 5})
