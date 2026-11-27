"""Experiment runner: tune on validation, refit on train+valid, evaluate test once.

Per protocol:
  1. split (per-user tie-safe or global); run leakage / tie checks.
  2. VALID stage: fit on train, evaluate on valid; grids for Item-CF and Biased MF. Biased MF uses
     validation-RMSE early stopping (patience / min_delta from the config); per-sweep train and validation
     curves are stored.
  3. Select hyper-parameters on validation only (criteria in the config). The number of ALS sweeps found by
     early stopping (``best_sweep``) is part of the frozen Biased MF configuration.
  4. TEST stage: refit the frozen configurations on train+valid (Biased MF with exactly ``best_sweep`` sweeps and
     no validation frame), evaluate on test (seeded models repeat over all configured seeds).
Nothing from the test split is read before step 4.
"""

from __future__ import annotations

import itertools
import logging
from typing import Callable

import numpy as np
import pandas as pd

from recsys.data.schema import ITEM, USER
from recsys.evaluation.stats import METHOD, bootstrap_ci, paired_bootstrap_diff
from recsys.experiments.evaluate import evaluate_constant_rating, evaluate_ranking, evaluate_rating
from recsys.experiments.tracking import memory_snapshot, timed
from recsys.models.baselines import BiasedMF, GlobalItemPopularity, ItemCF, RandomBaseline
from recsys.splits import SplitResult, global_temporal_split, per_user_chronological_split
from recsys.splits.checks import (
    assert_global_time_order, assert_mapper_train_only, assert_no_pair_overlap, assert_per_user_strict_time_order,
    assert_per_user_time_order, count_tied_groups_split, count_tied_timestamps_global,
)

log = logging.getLogger(__name__)


def make_split(interactions: pd.DataFrame, proto: dict) -> tuple[SplitResult, list[Callable]]:
    """Build the configured split and return it with its leakage checks."""
    if proto["kind"] == "per_user":
        tie_safe = proto.get("tie_safe", True)
        s = per_user_chronological_split(interactions, proto["valid_frac"], proto["test_frac"],
                                         proto["min_interactions"], tie_safe=tie_safe)
        return s, [assert_no_pair_overlap, assert_per_user_strict_time_order if tie_safe else assert_per_user_time_order]
    if proto["kind"] == "global":
        return global_temporal_split(interactions, tuple(proto["ratios"])), [assert_no_pair_overlap, assert_global_time_order]
    raise ValueError(f"unknown protocol kind {proto['kind']}")


def _strip(res: dict) -> dict:
    return {k: v for k, v in res.items() if not k.startswith("_")}


def _clean(r: dict) -> dict:
    d = dict(r)
    d["ranking"] = _strip(r["ranking"])
    return d


def _run_one(model, fit_df, eval_df, k, thr, fallback, rating=False, fit_kwargs=None) -> dict:
    """Fit + evaluate one model; returns metrics, timings and memory (per-user vectors under ``_per_user``)."""
    rec: dict = {"params": dict(model.params)}
    with timed(rec, "fit_seconds"):
        model.fit(fit_df, **(fit_kwargs or {}))
    assert_mapper_train_only(model.users, fit_df, USER)
    assert_mapper_train_only(model.items, fit_df, ITEM)
    with timed(rec, "eval_seconds"):  # scoring all evaluated users + metric computation
        rec["ranking"] = evaluate_ranking(model, fit_df, eval_df, fallback, k, thr)
        if rating:
            rec["rating"] = evaluate_rating(model, eval_df)
    rec["memory"] = memory_snapshot()
    if hasattr(model, "history") and model.history:
        rec["convergence"] = model.history
    return rec


def _ndcg_curve(params: dict, train, valid, pop, k, thr, every: int) -> list[dict]:
    """Diagnostic: validation nDCG@k (and RMSE) every ``every`` sweeps of one fit with the early-stopping settings.

    Uses validation only. Helps to see whether the RMSE-based stopping point is also good for ranking.
    """
    points: list[dict] = []

    def cb(model, sweep):
        if sweep % every == 0 or sweep == 1:
            h = evaluate_ranking(model, train, valid, pop, k, thr)["headline"]
            points.append({"sweep": sweep, "valid_ndcg": h["ndcg"], "valid_recall": h["recall"]})

    m = BiasedMF(**params)
    m.sweep_callback = cb
    m.fit(train, valid)
    return points


def run_protocol(interactions: pd.DataFrame, cfg: dict, proto: dict) -> dict:
    """Run the full tune/select/test procedure for one protocol and return a JSON-friendly result."""
    k, thr, sel = cfg["k"], cfg["positive_threshold"], cfg["selection"]
    split, checks = make_split(interactions, proto)
    for chk in checks:
        chk(split)
    tied = count_tied_timestamps_global(split) if proto["kind"] == "global" else count_tied_groups_split(split)
    out: dict = {"protocol": proto, "split_meta": split.meta, "checks_passed": [c.__name__ for c in checks],
                 "tied_groups_across_partitions": tied}
    if proto["kind"] == "per_user" and proto.get("tie_safe", True):
        assert tied == 0, "tie-safe split divided a (user, timestamp) group"
    train, valid, test = split.train, split.valid, split.test

    # ---- VALID stage ------------------------------------------------------------------
    pop_v = GlobalItemPopularity(thr)
    valid_res: dict = {"popularity": _run_one(pop_v, train, valid, k, thr, pop_v)}
    grid = sel["item_cf"]["grid"]
    icf = []
    for kn, sh in itertools.product(grid["k_neighbors"], grid["shrink"]):
        r = _run_one(ItemCF(kn, sh, thr, sel["item_cf"].get("block_size", 512)), train, valid, k, thr, pop_v)
        icf.append(r)
        log.info("valid item_cf k=%s shrink=%s ndcg=%.4f", kn, sh, r["ranking"]["headline"]["ndcg"])
    mf_cfg = sel["biased_mf"]
    es = mf_cfg["early_stopping"]
    mf = []
    for nf, rg in itertools.product(mf_cfg["grid"]["n_factors"], mf_cfg["grid"]["reg"]):
        m = BiasedMF(nf, rg, es["max_sweeps"], mf_cfg["tuning_seed"], patience=es["patience"], min_delta=es["min_delta"])
        r = _run_one(m, train, valid, k, thr, pop_v, rating=True, fit_kwargs={"valid": valid})
        mf.append(r)
        c = r["convergence"]
        log.info("valid bmf f=%s reg=%s best_sweep=%s/%s stopped=%s rmse=%.4f ndcg=%.4f", nf, rg, c["best_sweep"],
                 c["n_sweeps_run"], c["stopped_early"], r["rating"]["rmse_warm"], r["ranking"]["headline"]["ndcg"])

    best_icf = max(icf, key=lambda r: r["ranking"]["headline"]["ndcg"])
    best_mf_rmse = min(mf, key=lambda r: r["rating"]["rmse_warm"])
    best_mf_ndcg = max(mf, key=lambda r: r["ranking"]["headline"]["ndcg"])

    def frozen(r):  # the early-stopped sweep count becomes part of the frozen configuration
        return {**r["params"], "best_sweep": r["convergence"]["best_sweep"], "hit_max_sweeps": r["convergence"]["hit_max_sweeps"]}

    out["selected"] = {"item_cf": best_icf["params"], "biased_mf_rmse": frozen(best_mf_rmse), "biased_mf_ndcg": frozen(best_mf_ndcg)}
    out["selection_criteria"] = {"item_cf": sel["item_cf"]["criterion"], "biased_mf_rmse": "min validation RMSE (warm pairs)",
                                 "biased_mf_ndcg": "max validation headline nDCG@10", "data": "validation split only"}
    grid_edges = {"item_cf": {"k_neighbors": best_icf["params"]["k_neighbors"] == max(grid["k_neighbors"]),
                              "shrink": best_icf["params"]["shrink"] == max(grid["shrink"])},
                  "biased_mf_rmse": {"n_factors": best_mf_rmse["params"]["n_factors"] == max(mf_cfg["grid"]["n_factors"])},
                  "biased_mf_ndcg": {"n_factors": best_mf_ndcg["params"]["n_factors"] == max(mf_cfg["grid"]["n_factors"])}}
    out["selected_at_grid_edge"] = grid_edges
    out["valid"] = {"popularity": _clean(valid_res["popularity"]), "item_cf_grid": [_clean(r) for r in icf],
                    "biased_mf_grid": [_clean(r) for r in mf]}
    # validation nDCG-vs-sweep diagnostics for the two selected MF configurations (validation data only)
    out["mf_ndcg_curves"] = {name: _ndcg_curve({**best["params"]}, train, valid, pop_v, k, thr, mf_cfg.get("ndcg_curve_every", 2))
                             for name, best in (("biased_mf_rmse", best_mf_rmse), ("biased_mf_ndcg", best_mf_ndcg))}

    # ---- TEST stage: refit on train+valid, evaluate on test once ----------------------
    fit_df = pd.concat([train, valid], ignore_index=True)
    pop = GlobalItemPopularity(thr)
    test_models: dict[str, list] = {"popularity": [_run_one(pop, fit_df, test, k, thr, pop)]}
    test_models["item_cf"] = [_run_one(ItemCF(**best_icf["params"]), fit_df, test, k, thr, pop)]
    for label, best in (("biased_mf_rmse_tuned", best_mf_rmse), ("biased_mf_ndcg_tuned", best_mf_ndcg)):
        runs = []
        for sd in cfg["seeds"]:
            p = {**best["params"], "seed": sd, "n_iters": best["convergence"]["best_sweep"], "patience": 0}
            r = _run_one(BiasedMF(**p), fit_df, test, k, thr, pop, rating=True)
            runs.append(r)
        test_models[label] = runs
    test_models["random"] = [_run_one(RandomBaseline(sd), fit_df, test, k, thr, pop) for sd in cfg["seeds"]]
    out["test_reference_rating"] = evaluate_constant_rating(fit_df, test)
    out["test_fit_sizes"] = {"fit_rows": len(fit_df), "test_rows": len(test)}
    out["test"] = _aggregate(test_models, cfg)
    return out


def _aggregate(models: dict[str, list], cfg: dict) -> dict:
    """Mean/std over seeds, bootstrap CIs over users (first seed) and explicit paired comparisons."""
    bs = cfg["bootstrap"]
    agg: dict = {}
    vec: dict = {}
    for name, runs in models.items():
        entry: dict = {"n_runs": len(runs), "params": runs[0]["params"],
                       "fit_seconds": [r["fit_seconds"] for r in runs], "eval_seconds": [r["eval_seconds"] for r in runs],
                       "peak_rss_mb_cumulative": max(r["memory"]["peak_rss_mb"] or 0 for r in runs),
                       "coverage": runs[0]["ranking"]["coverage"]}
        for part in ("headline", "all_relevant"):
            for metric in ("recall", "ndcg"):
                v = np.array([r["ranking"][part][metric] for r in runs])
                entry[f"{part}_{metric}_mean"], entry[f"{part}_{metric}_std"] = float(v.mean()), float(v.std(ddof=0))
        entry["headline_users"] = runs[0]["ranking"]["headline"]["n_users"]
        pu = runs[0]["ranking"]["_per_user"]
        entry["headline_recall_ci95"] = bootstrap_ci(pu["recall"], bs["n_boot"], bs["seed"])
        entry["headline_ndcg_ci95"] = bootstrap_ci(pu["ndcg"], bs["n_boot"], bs["seed"])
        vec[name] = pu
        if "rating" in runs[0]:
            for key in ("rmse_all_rows", "mae_all_rows", "rmse_warm", "mae_warm"):
                v = np.array([r["rating"][key] for r in runs])
                entry[f"{key}_mean"], entry[f"{key}_std"] = float(v.mean()), float(v.std(ddof=0))
            entry["rating_rows"] = {"n_rows": runs[0]["rating"]["n_rows"], "n_warm_rows": runs[0]["rating"]["n_warm_rows"]}
        agg[name] = entry

    def cmp(a: str, b: str) -> dict:
        assert vec[a]["users"] == vec[b]["users"], "paired comparison requires identical evaluated users"
        return {"a": a, "b": b, "n_users": len(vec[a]["users"]),
                **{f"{m}": paired_bootstrap_diff(vec[a][m], vec[b][m], bs["n_boot"], bs["seed"]) for m in ("recall", "ndcg")}}

    agg["_paired_comparisons"] = {"method": METHOD, "n_boot": bs["n_boot"], "seed": bs["seed"], "confidence": 0.95,
                                  "primary": cmp("item_cf", "popularity"),
                                  "others_vs_item_cf": [cmp(n, "item_cf") for n in agg if n not in ("item_cf",) and not n.startswith("_")]}
    return agg
