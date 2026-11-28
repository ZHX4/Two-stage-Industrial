"""Stage-1 experiment runner: grid extension rule, gates, cold handling, leakage and an end-to-end toy run."""

import copy
import json
import time

import numpy as np
import pandas as pd
import pytest

pytest.importorskip("torch")

from recsys.data.schema import EVENT, ITEM, TIME, USER, VALUE  # noqa: E402
from recsys.experiments.guard import GateExceeded, ResourceGuard  # noqa: E402
from recsys.experiments.retrieval import (  # noqa: E402
    SanityGateFailed, evaluate_candidates, grid_search, render_tables, run_experiment, run_smoke,
)
from recsys.models.baselines import GlobalItemPopularity  # noqa: E402
from recsys.splits import global_temporal_split  # noqa: E402

GATES = {"max_gpu_alloc_gib": 4.0, "max_total_hours": 6.0, "projection_safety_factor": 1.25,
         "min_available_ram_gib_start": 2.0, "min_available_commit_gib_start": 3.0,
         "min_available_ram_gib": 0.75, "min_available_commit_gib": 1.0, "training_start_wait_seconds": 0}
CFG = {
    "experiment": "toy", "positive_threshold": 4.0, "budgets": [5, 10], "selection_budget": 5, "tuning_seed": 1,
    "seeds": [1, 2], "bootstrap": {"n_boot": 50, "seed": 0},
    "protocols": {"primary": {"name": "pu", "kind": "per_user", "valid_frac": 0.1, "test_frac": 0.1, "min_interactions": 5},
                  "secondary": {"name": "gl", "kind": "global", "ratios": [0.8, 0.1, 0.1]}},
    "two_tower": {"grid": {"dim": [8], "temperature": [0.1], "lr": [0.02, 0.03]}, "extensions": {},
                  "fixed": {"batch_size": 128, "dropout": 0.0, "history": 5, "weight_decay": 0.0, "max_epochs": 12,
                            "patience": 4, "min_delta": 1e-4, "device": "cpu"}},
    "item_cf": {"grid": {"k_neighbors": [5, 10], "shrink": [0]}, "extensions": {}, "block_size": 16},
    "smoke": {"epochs": 2}, "gates": GATES,
}
ITEMS = pd.DataFrame({ITEM: np.arange(80), "genres": [("A", "B", "C", "D")[i // 20] for i in range(80)]})


def _data() -> pd.DataFrame:
    """Four taste groups (so a learned model can beat popularity); a few users join late (cold in the global split)."""
    rng = np.random.default_rng(7)
    rows = []
    for u in range(160):
        group = u % 4
        items = rng.choice(np.arange(group * 20, group * 20 + 20), 14, replace=False)
        start = 100_000 if u >= 150 else 0
        times = np.sort(rng.integers(0, 10_000, 14)) + start
        rows += [(u, int(i), 5.0 if rng.random() < 0.85 else 2.0, int(t)) for i, t in zip(items, times)]
    return pd.DataFrame(rows, columns=[USER, ITEM, VALUE, TIME]).assign(**{EVENT: "rating"})


def _guard(**kw):
    free = {"total_gib": 16.0, "available_gib": 8.0, "commit_available_gib": 8.0}
    return ResourceGuard(GATES, memory_fn=lambda: free, gpu_fn=lambda: (0.0, 0.0), sample_seconds=0,
                         device_fn=lambda: None, **kw)


def test_grid_search_extends_only_edges_that_are_still_rising():
    scores = {1: 0.1, 2: 0.2, 4: 0.3, 8: 0.35}
    seen = []

    def evaluate(p):
        seen.append(p)
        return {"grid_params": p, "score": scores[p["k"]] - (0.0 if p["s"] == 10 else 0.01)}

    runs, best, edges = grid_search(evaluate, {"k": [1, 2, 4], "s": [0, 10, 20]}, {"k": [None, 8], "s": [None, 40]})
    assert best["grid_params"] == {"k": 8, "s": 10} and len(runs) == 10
    assert edges["k"] == {"side": "high", "rising": True, "extended_to": 8, "final_best_at_extension": True}
    assert "s" not in edges  # best s is interior
    flat = grid_search(lambda p: {"grid_params": p, "score": 1.0}, {"k": [1, 2]}, {"k": [0, 3]})
    assert len(flat[0]) == 2 and flat[2]["k"]["rising"] is False


def test_guard_raises_for_each_gate_and_remembers_the_minimum():
    memory = {"total_gib": 16.0, "available_gib": 8.0, "commit_available_gib": 8.0}
    gpu, now = [0.0], [0.0]
    make = lambda: ResourceGuard(GATES, memory_fn=lambda: dict(memory), gpu_fn=lambda: (gpu[0], gpu[0]),  # noqa: E731
                                 clock=lambda: now[0], sample_seconds=0, device_fn=lambda: None)
    g = make()
    g.preflight()
    g.check("ok")
    gpu[0] = 4.5
    with pytest.raises(GateExceeded, match="GPU"):
        g.check()
    gpu[0], now[0] = 0.0, 6.5 * 3600
    with pytest.raises(GateExceeded, match="elapsed"):
        g.check()
    now[0] = 0.0
    for key, label in (("available_gib", "physical"), ("commit_available_gib", "commit")):
        g = make()
        memory[key] = 0.1
        g._sample()                  # the background sampler sees a dip that recovers before the check
        memory[key] = 8.0
        with pytest.raises(GateExceeded, match=label):
            g.check()
    memory["available_gib"] = 1.0
    with pytest.raises(GateExceeded, match="preflight"):
        make().preflight()


def test_every_training_start_pauses_for_the_ram_floor_then_stops():
    memory = {"total_gib": 16.0, "available_gib": 1.9, "commit_available_gib": 8.0}
    now = [0.0]
    g = ResourceGuard({**GATES, "training_start_wait_seconds": 60}, memory_fn=lambda: dict(memory),
                      gpu_fn=lambda: (0.0, 0.0), clock=lambda: now[0], sample_seconds=0, device_fn=lambda: None)

    def recover(seconds):                    # memory is freed during the first pause
        now[0] += seconds
        memory["available_gib"] = 2.5

    g.before_training(sleep=recover)
    g.before_training(sleep=recover)
    memory["available_gib"] = 1.0            # a LATER training is held to the same floor
    with pytest.raises(GateExceeded, match="before training"):
        g.before_training(sleep=lambda seconds: now.__setitem__(0, now[0] + seconds))
    s = g.summary()
    assert (s["trainings_started"], s["training_pauses"], s["min_available_ram_at_training_start_gib"]) == (2, 1, 2.5)


def test_gpu_device_samples_are_aggregated_and_failures_counted():
    samples = iter([{"utilization_pct": 5.0, "memory_used_mib": 900.0, "memory_total_mib": 12288.0},
                    {"utilization_pct": 40.0, "memory_used_mib": 2100.0, "memory_total_mib": 12288.0},
                    None,
                    {"utilization_pct": 80.0, "memory_used_mib": 1500.0, "memory_total_mib": 12288.0}])
    free = {"total_gib": 16.0, "available_gib": 8.0, "commit_available_gib": 8.0}
    g = ResourceGuard(GATES, memory_fn=lambda: free, gpu_fn=lambda: (0.0, 0.0), sample_seconds=0,
                      device_fn=lambda: next(samples))
    for _ in range(3):
        g._sample_device()
    d = g.summary()["gpu_device"]
    assert (d["utilization_samples"], d["failed_samples"]) == (2, 1)
    assert d["utilization_mean_pct"] == 60.0 and d["utilization_max_pct"] == 80.0
    assert d["peak_memory_used_mib"] == 2100.0 and d["at_start"]["memory_used_mib"] == 900.0


def test_real_gpu_device_sample_is_plausible_or_unavailable():
    from recsys.experiments.guard import gpu_device_sample

    d = gpu_device_sample()
    if d is None:
        pytest.skip("nvidia-smi not available")
    assert 0 <= d["utilization_pct"] <= 100 and 0 < d["memory_used_mib"] <= d["memory_total_mib"]


def test_the_background_sampler_collects_device_samples_during_a_run():
    free = {"total_gib": 16.0, "available_gib": 8.0, "commit_available_gib": 8.0}
    d = {"utilization_pct": 7.0, "memory_used_mib": 1000.0, "memory_total_mib": 12288.0}
    g = ResourceGuard(GATES, memory_fn=lambda: free, gpu_fn=lambda: (0.0, 0.0), sample_seconds=0.01,
                      device_fn=lambda: d, device_seconds=0.02)
    time.sleep(0.3)
    g.close()
    assert g.summary()["gpu_device"]["utilization_samples"] >= 2


def test_cold_users_get_popularity_and_cold_items_are_counted():
    split = global_temporal_split(_data())
    fit = pd.concat([split.train, split.valid])
    cold_user = int(sorted(set(split.test[USER]) - set(fit[USER]))[0])
    pop = GlobalItemPopularity()
    pop.fit(fit)
    test = pd.concat([split.test, pd.DataFrame([(0, 999, 5.0, 200_000, "rating")],
                                               columns=[USER, ITEM, VALUE, TIME, EVENT])])
    r = evaluate_candidates(pop, fit, test, pop, [5, 10], 4.0)
    cov = r["coverage"]
    assert cov["users_cold_fallback"] >= 1 and cov["relevant_pairs_dropped_cold_user"] > 0
    assert cov["relevant_pairs_dropped_cold_item"] >= 1
    assert cold_user not in r["_per_user"]["users"]
    for m in ("5", "10"):
        b = r["budgets"][m]
        assert b["all_relevant"]["n_users"] > b["headline"]["n_users"] - 1
        assert b["all_relevant"]["relevant_total"] > b["headline"]["relevant_total"]
    assert r["budgets"]["5"]["headline"]["macro_recall"] <= r["budgets"]["10"]["headline"]["macro_recall"]


def _run(data, tmp_path, name):
    art = tmp_path / name
    art.mkdir()
    result = {"config": CFG, "config_fingerprint": "x", "run_id": name,
              "dataset": {"version": "toy", "archive_sha256": None},
              "provenance": {"git": {"commit": None, "working_tree_clean": False},
                             "source_manifest": {"tree_sha256": "0" * 64}}}
    return run_experiment(data, ITEMS, CFG, _guard(), art, result), art


def _stable(obj):
    def drop(o):
        if isinstance(o, dict):
            return {k: drop(v) for k, v in o.items()
                    if not k.endswith("seconds") and k not in ("memory", "best_validation_checkpoint")}
        return [drop(v) for v in o] if isinstance(o, list) else o

    return json.dumps(drop(obj), sort_keys=True, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))


def test_end_to_end_both_protocols_and_selection_ignores_test_labels(tmp_path):
    data = _data()
    result, art = _run(data, tmp_path, "a")
    for pr in result["protocols"].values():
        v, t = pr["validation"], pr["test"]
        assert v["sanity"]["passed"] and v["determinism"]["identical_curves"]
        assert t["models"]["two_tower"]["n_runs"] == 2
        for name in ("popularity", "item_cf", "two_tower"):
            small, large = (t["models"][name]["budgets"][m]["headline_macro_recall_mean"] for m in ("5", "10"))
            assert 0 <= small <= large <= 1
        for run in t["runs"]["two_tower"]:
            assert run["convergence"]["n_epochs_run"] == v["selected"]["two_tower_best_epoch"]
        assert all((art / a["file"]).stat().st_size == a["bytes"] for a in t["artifacts"])
    text = render_tables(result)
    assert "Two-Tower" in text and "Paired bootstrap" in text
    json.dumps(result, default=lambda o: o.tolist() if hasattr(o, "tolist") else str(o))

    # mutation guard: change only the test ratings of the per-user protocol; validation and selection must not move
    from recsys.splits import per_user_chronological_split

    flipped = data.copy()
    idx = per_user_chronological_split(data, 0.1, 0.1, 5).test.index
    flipped.loc[idx, VALUE] = 7.0 - flipped.loc[idx, VALUE]
    cfg = copy.deepcopy(CFG)
    cfg["protocols"] = {"primary": CFG["protocols"]["primary"]}
    art_b = tmp_path / "b"
    art_b.mkdir()
    other = run_experiment(flipped, ITEMS, cfg, _guard(), art_b, {})
    assert _stable(other["protocols"]["primary"]["validation"]) == _stable(result["protocols"]["primary"]["validation"])
    # ... while the test metrics do react to the changed labels (the check is not vacuous)
    assert _stable(other["protocols"]["primary"]["test"]["models"]) != _stable(result["protocols"]["primary"]["test"]["models"])


def test_sanity_gate_stops_before_any_test_stage(tmp_path, monkeypatch):
    import recsys.experiments.retrieval as r

    monkeypatch.setattr(r, "run_validation", lambda *a, **k: {"sanity": {"passed": False}})
    monkeypatch.setattr(r, "run_test", lambda *a, **k: pytest.fail("test split touched"))
    with pytest.raises(SanityGateFailed):
        run_experiment(_data(), ITEMS, CFG, _guard(), tmp_path, {})


def test_smoke_reports_projection_and_gates():
    out = run_smoke(_data(), ITEMS, CFG, _guard())
    assert out["passed"] and set(out["gates"]) == {"gpu_allocation_ok", "projected_time_ok", "system_memory_ok"}
    p = out["projection"]
    assert p["two_tower_fits"] == 2 * (2 + 3 + 1 + 2) and p["projected_hours_worst_case"] > 0
    assert len(out["two_tower"]["convergence"]["epochs"]) == 2 and "test" not in out
