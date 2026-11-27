"""End-to-end run of the experiment runner on synthetic data, both protocols."""

import json

import numpy as np
import pandas as pd

from recsys.data.schema import EVENT, ITEM, TIME, USER, VALUE
from recsys.experiments.reporting import render_tables
from recsys.experiments.runner import run_protocol


def _data():
    rng = np.random.default_rng(5)
    rows = []
    pop = np.arange(60)
    for u in range(120):
        items = rng.choice(60, 25, replace=False, p=np.linspace(2, 1, 60) / np.linspace(2, 1, 60).sum())
        times = np.sort(rng.integers(0, 10_000, 25))
        for it, t in zip(items, times):
            rows.append((u, int(it), float(rng.integers(1, 6)), int(t) + 1_000_000 * 0))
    return pd.DataFrame(rows, columns=[USER, ITEM, VALUE, TIME]).assign(**{EVENT: "rating"})


CFG = {"k": 10, "positive_threshold": 4.0, "seeds": [1, 2], "bootstrap": {"n_boot": 50, "seed": 0},
       "experiment": "toy", "config_fingerprint": "x", "dataset": {"version": "toy", "archive_sha256": None},
       "selection": {"item_cf": {"criterion": "ndcg@10", "grid": {"k_neighbors": [5, 10], "shrink": [0, 5]}},
                     "biased_mf": {"early_stopping": {"max_sweeps": 6, "patience": 2, "min_delta": 1e-4}, "criteria": ["rmse", "ndcg@10"], "tuning_seed": 1,
                                   "grid": {"n_factors": [0, 4], "reg": [0.1]}}}}


def test_both_protocols_end_to_end_and_report_renders():
    result = {"config": CFG, "config_fingerprint": "x", "dataset": CFG["dataset"], "protocols": {}}
    for key, proto in (("primary", {"name": "pu", "kind": "per_user", "valid_frac": 0.1, "test_frac": 0.1, "min_interactions": 5}),
                       ("secondary", {"name": "gl", "kind": "global", "ratios": [0.8, 0.1, 0.1]})):
        r = run_protocol(_data(), CFG, proto)
        assert r["checks_passed"]
        t = r["test"]
        models = {"random", "popularity", "item_cf", "biased_mf_rmse_tuned", "biased_mf_ndcg_tuned"}
        assert set(t) == models | {"_paired_comparisons"}
        pc = t["_paired_comparisons"]["primary"]
        assert (pc["a"], pc["b"]) == ("item_cf", "popularity") and pc["ndcg"]["n_boot"] == 50 and pc["ndcg"]["seed"] == 0
        assert pc["ndcg"]["ci_low"] <= pc["ndcg"]["mean_diff"] <= pc["ndcg"]["ci_high"] and pc["n_users"] == t["item_cf"]["headline_users"]
        assert r["tied_groups_across_partitions"] == 0
        for e in (t[m] for m in models):
            assert 0 <= e["headline_recall_mean"] <= 1 and 0 <= e["headline_ndcg_mean"] <= 1
        assert t["biased_mf_rmse_tuned"]["n_runs"] == 2
        result["protocols"][key] = r
    md = render_tables(result)
    assert "Global Item Popularity" in md and "RMSE" in md and "Paired bootstrap: Item-CF minus Popularity" in md
    json.dumps(result, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


def _stable(obj):
    """JSON string of ``obj`` without wall-clock timings and memory snapshots (non-deterministic by nature)."""
    def drop(o):
        if isinstance(o, dict):
            return {k: drop(v) for k, v in o.items() if not k.endswith("_seconds") and k != "memory"}
        if isinstance(o, list):
            return [drop(v) for v in o]
        return o
    return json.dumps(drop(obj), default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o), sort_keys=True)


def test_selection_and_validation_results_independent_of_test_labels():
    """Audit: hyper-parameter selection and every validation number must not change when ONLY test-split
    ratings are altered (guards against test data leaking into tuning)."""
    from recsys.splits import global_temporal_split, per_user_chronological_split
    base = _data()
    for kind, proto, splitter in (
        ("per_user", {"name": "pu", "kind": "per_user", "valid_frac": 0.1, "test_frac": 0.1, "min_interactions": 5},
         lambda d: per_user_chronological_split(d, 0.1, 0.1, 5)),
        ("global", {"name": "gl", "kind": "global", "ratios": [0.8, 0.1, 0.1]},
         lambda d: global_temporal_split(d, (0.8, 0.1, 0.1))),
    ):
        test_idx = splitter(base).test.index
        flipped = base.copy()
        flipped.loc[test_idx, VALUE] = 6.0 - flipped.loc[test_idx, VALUE]  # 1<->5, 2<->4: all test labels change
        assert not flipped.loc[test_idx, VALUE].equals(base.loc[test_idx, VALUE])
        a, b = run_protocol(base, CFG, proto), run_protocol(flipped, CFG, proto)
        assert a["selected"] == b["selected"], kind
        assert _stable(a["valid"]) == _stable(b["valid"]), kind
        # ... while the test metrics DO react to the changed test labels (the test is not vacuous)
        assert a["test"]["item_cf"]["headline_ndcg_mean"] != b["test"]["item_cf"]["headline_ndcg_mean"]
