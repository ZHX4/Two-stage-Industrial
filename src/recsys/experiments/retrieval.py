"""Phase 4 Stage-1 experiment: tune on validation, refit on train+valid, measure candidate recall on test.

Generators compared on identical users, ground truth and seen-item exclusion: Global Item Popularity,
Item-CF (re-tuned on validation candidate recall) and the Two-Tower model.

Cold handling, identical for both protocols and always relative to the data a model was fitted on:

* cold user (no fit row): excluded from ``headline``; in ``all_relevant`` receives the popularity list.
  Cannot occur in the per-user protocol (asserted by the counts, never assumed).
* cold item (no fit row): never retrievable; dropped from ``headline`` ground truth (counted), kept in the
  ``all_relevant`` denominator.
* warm user without a positive / warm item without a positive: Two-Tower specific, see
  ``recsys.models.two_tower``. Both are counted in the results.

All validation stages (every protocol) run before any test split is evaluated.
"""

from __future__ import annotations

import hashlib
import itertools
import logging
import math
from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from recsys.data.schema import ITEM, USER, VALUE
from recsys.evaluation.ground_truth import relevant_items, seen_items, warm_relevant_items
from recsys.evaluation.metrics import candidate_recall, macro_candidate_recall
from recsys.evaluation.stats import METHOD, bootstrap_ci, paired_bootstrap_diff
from recsys.experiments.evaluate import build_rankings
from recsys.experiments.guard import ResourceGuard
from recsys.experiments.runner import make_split
from recsys.experiments.tracking import memory_snapshot, timed
from recsys.models.baselines import Baseline, GlobalItemPopularity, ItemCF
from recsys.models.two_tower import TwoTower
from recsys.splits.checks import (assert_mapper_train_only, cold_start_report, count_tied_groups_split,
                                  count_tied_timestamps_global, validate_candidate_lists)

log = logging.getLogger(__name__)
MODELS = ("popularity", "item_cf", "two_tower")
PAIRS = (("two_tower", "item_cf"), ("two_tower", "popularity"), ("item_cf", "popularity"))


class SanityGateFailed(RuntimeError):
    """The Two-Tower did not beat popularity on validation: investigate before touching the test split."""


def evaluate_candidates(model: Baseline, fit_df: pd.DataFrame, eval_df: pd.DataFrame,
                        fallback: GlobalItemPopularity, budgets: list[int], threshold: float) -> dict:
    """Candidate recall of ``model`` at every budget (smaller budgets are prefixes of the largest list)."""
    truth_all = relevant_items(eval_df, threshold)
    truth_warm, warm_report = warm_relevant_items(fit_df, eval_df, threshold)
    users, warm_users = sorted(truth_all), sorted(truth_warm)
    candidates, n_fallback = build_rankings(model, users, fallback, max(budgets))
    seen, catalogue = seen_items(fit_df), set(model.item_ids.tolist())
    without_positive = catalogue - set(fit_df.loc[fit_df[VALUE] >= threshold, ITEM].tolist())
    no_history = set(fit_df[USER]) - set(fit_df.loc[fit_df[VALUE] >= threshold, USER])
    out: dict = {"budgets": {}, "_per_user": {"users": warm_users}, "coverage": {
        **warm_report, "users_cold_fallback": n_fallback,
        "evaluated_users_without_fit_positive": len(no_history & set(warm_users)),
        "fit_users_without_positive": len(no_history), "fit_items": len(catalogue),
        "fit_items_without_positive": len(without_positive), **cold_start_report(fit_df, eval_df)}}
    for m in budgets:
        top = {u: c[:m] for u, c in candidates.items()}
        report = validate_candidate_lists(top, seen, m, m, catalogue)
        slots = sum(len(top[u]) for u in warm_users)
        out["budgets"][str(m)] = {
            "headline": macro_candidate_recall(top, truth_warm),
            "all_relevant": macro_candidate_recall(top, truth_all),
            "short_lists": report["short_lists"],
            "no_positive_item_share": sum(i in without_positive for u in warm_users for i in top[u]) / slots,
        }
        out["_per_user"][str(m)] = np.array([candidate_recall(top[u], truth_warm[u]) for u in warm_users])
    if isinstance(model, ItemCF):  # zero-score candidates are filled in item-id order: disclose how many
        for m, share in _zero_score_share(model, warm_users, candidates, budgets).items():
            out["budgets"][m]["zero_score_share"] = share
    return out


def _zero_score_share(model: ItemCF, users: list, candidates: dict, budgets: list[int]) -> dict:
    column = {item: n for n, item in enumerate(model.item_ids.tolist())}
    index = model.user_index(users)
    zeros, slots = {m: 0 for m in budgets}, {m: 0 for m in budgets}
    for s in range(0, len(users), 1024):
        scores = model.score(index[s:s + 1024])
        for row, u in zip(scores, users[s:s + 1024]):
            z = row[[column[i] for i in candidates[u]]] == 0
            for m in budgets:
                zeros[m] += int(z[:m].sum())
                slots[m] += len(z[:m])
    return {str(m): zeros[m] / slots[m] for m in budgets}


def grid_search(evaluate: Callable[[dict], dict], grid: dict, extensions: dict) -> tuple[list, dict, dict]:
    """Full grid, then one extension step per axis whose best value is at an edge and still rising (D29).

    Args:
        evaluate: ``params -> record`` where the record has ``grid_params`` (equal to ``params``) and ``score``.
        grid: axis -> values.
        extensions: axis -> ``[value below the grid or None, value above the grid or None]``.

    Returns:
        ``(all records, best record, edge report)``.
    """
    results = [evaluate(dict(zip(grid, v))) for v in itertools.product(*grid.values())]
    best = max(results, key=lambda r: r["score"])
    edges, extra = {}, []
    for axis, values in grid.items():
        values = sorted(values)
        if len(values) < 2:
            continue
        low, high = extensions.get(axis, [None, None])
        for side, edge, neighbour, beyond in (("low", values[0], values[1], low), ("high", values[-1], values[-2], high)):
            if best["grid_params"][axis] != edge:
                continue
            other = next(r for r in results if r["grid_params"] == {**best["grid_params"], axis: neighbour})
            rising = best["score"] > other["score"]
            edges[axis] = {"side": side, "rising": rising, "extended_to": beyond if rising else None}
            if rising and beyond is not None:
                extra.append({**best["grid_params"], axis: beyond})
    results += [evaluate(p) for p in extra]
    best = max(results, key=lambda r: r["score"])
    for axis, report in edges.items():
        ext = report["extended_to"]
        report["final_best_at_extension"] = ext is not None and best["grid_params"][axis] == ext
    return results, best, edges


def _fit_eval(model: Baseline, fit_df, eval_df, fallback, cfg: dict, guard: ResourceGuard, **fit_kwargs) -> dict:
    """Fit and evaluate one generator; ``fallback`` may be the model itself (popularity)."""
    rec: dict = {"params": dict(model.params)}
    if isinstance(model, TwoTower):
        guard.before_training()
    with timed(rec, "fit_seconds"):
        model.fit(fit_df, **fit_kwargs)
    assert_mapper_train_only(model.users, fit_df, USER)
    assert_mapper_train_only(model.items, fit_df, ITEM)
    with timed(rec, "eval_seconds"):
        rec["ranking"] = evaluate_candidates(model, fit_df, eval_df, fallback, cfg["budgets"], cfg["positive_threshold"])
    rec["memory"] = memory_snapshot()
    if isinstance(model, TwoTower):
        rec["convergence"] = model.history
    guard.check(model.name)
    return rec


def _strip(rec: dict) -> dict:
    return {**rec, "ranking": {k: v for k, v in rec["ranking"].items() if not k.startswith("_")}}


def _score(rec: dict, cfg: dict) -> float:
    return rec["ranking"]["budgets"][str(cfg["selection_budget"])]["headline"]["macro_recall"]


def _two_tower(items: pd.DataFrame, cfg: dict, params: dict) -> TwoTower:
    base = {**cfg["two_tower"]["fixed"], "threshold": cfg["positive_threshold"], "seed": cfg["tuning_seed"],
            "selection_budget": cfg["selection_budget"], "budgets": cfg["budgets"]}
    return TwoTower(items, **{**base, **params})


def _artifact(path: Path, root: Path) -> dict:
    """Name (relative to the artifact root), size and SHA-256 of one large file kept outside Git."""
    return {"file": path.relative_to(root).as_posix(), "bytes": path.stat().st_size,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}


def _split(interactions: pd.DataFrame, proto: dict):
    split, checks = make_split(interactions, proto)
    for check in checks:
        check(split)
    tied = count_tied_timestamps_global(split) if proto["kind"] == "global" else count_tied_groups_split(split)
    assert tied == 0, f"{tied} timestamp groups shared across partitions"
    return split, {"protocol": proto, "split_meta": split.meta, "checks_passed": [c.__name__ for c in checks]}


def run_validation(interactions: pd.DataFrame, items: pd.DataFrame, cfg: dict, proto: dict,
                   guard: ResourceGuard, art: Path) -> dict:
    """Tune Item-CF and the Two-Tower on validation (fit on train); repeat the winner to test determinism."""
    split, out = _split(interactions, proto)
    train, valid = split.train, split.valid
    pop = GlobalItemPopularity(cfg["positive_threshold"])
    popularity = _fit_eval(pop, train, valid, pop, cfg, guard)

    def item_cf(params: dict) -> dict:
        model = ItemCF(**params, threshold=cfg["positive_threshold"], block_size=cfg["item_cf"]["block_size"])
        rec = _fit_eval(model, train, valid, pop, cfg, guard)
        rec.update(grid_params=params, score=_score(rec, cfg))
        log.info("valid item_cf %s score=%.5f", params, rec["score"])
        return rec

    icf_runs, icf_best, icf_edges = grid_search(item_cf, cfg["item_cf"]["grid"], cfg["item_cf"]["extensions"])

    kept: dict = {"score": -math.inf}

    def two_tower(params: dict) -> dict:
        model = _two_tower(items, cfg, params)
        rec = _fit_eval(model, train, valid, pop, cfg, guard, valid=valid,
                        on_epoch=lambda _: guard.check("two_tower epoch"))
        rec.update(grid_params=params, score=_score(rec, cfg))
        log.info("valid two_tower %s score=%.5f best_epoch=%s", params, rec["score"], rec["convergence"]["best_epoch"])
        if rec["score"] > kept["score"]:
            kept.update(score=rec["score"], model=model, record=rec)
        return rec

    tt_runs, tt_best, tt_edges = grid_search(two_tower, cfg["two_tower"]["grid"], cfg["two_tower"]["extensions"])
    assert kept["record"] is tt_best
    model = kept["model"]
    checkpoint = art / f"{proto['name']}_best_validation.pt"
    model.save(checkpoint)

    # same configuration and seed once more: is training reproducible on this machine?
    guard.before_training()
    repeat = _two_tower(items, cfg, tt_best["grid_params"]).fit(
        train, valid, on_epoch=lambda _: guard.check("determinism repeat"))
    trace = lambda m: np.array([[e["train_loss"], *(e[f"valid_recall@{b}"] for b in cfg["budgets"])]  # noqa: E731
                                for e in m.history["epochs"]])
    a, b = trace(model), trace(repeat)
    determinism = {"same_epoch_count": len(a) == len(b),
                   "identical_curves": a.shape == b.shape and bool(np.array_equal(a, b)),
                   "identical_item_embeddings": bool(np.array_equal(model.item_embeddings(), repeat.item_embeddings())),
                   "max_abs_item_embedding_diff": float(np.abs(model.item_embeddings() - repeat.item_embeddings()).max()),
                   "max_abs_curve_diff": float(np.abs(a - b).max()) if a.shape == b.shape else None,
                   "deterministic_flag": model.params["deterministic"], "device": str(model.device)}
    log.info("determinism %s", determinism)

    pop_score = _score(popularity, cfg)
    out.update({
        "popularity": _strip(popularity),
        "item_cf_grid": [_strip(r) for r in icf_runs], "two_tower_grid": [_strip(r) for r in tt_runs],
        "selected": {"item_cf": icf_best["params"], "two_tower": tt_best["params"],
                     "two_tower_best_epoch": tt_best["convergence"]["best_epoch"]},
        "selection_criterion": f"max validation macro candidate recall@{cfg['selection_budget']} (headline)",
        "grid_edges": {"item_cf": icf_edges, "two_tower": tt_edges},
        "determinism": determinism,
        "sanity": {"two_tower_score": tt_best["score"], "popularity_score": pop_score,
                   "item_cf_score": icf_best["score"], "passed": tt_best["score"] > pop_score},
        "best_validation_checkpoint": _artifact(checkpoint, art),
    })
    return out


def run_test(interactions: pd.DataFrame, items: pd.DataFrame, cfg: dict, proto: dict, selected: dict,
             guard: ResourceGuard, art: Path) -> dict:
    """Refit the frozen configurations on train+valid and evaluate the test split once."""
    split, _ = _split(interactions, proto)
    fit_df = pd.concat([split.train, split.valid], ignore_index=True)
    test = split.test
    pop = GlobalItemPopularity(cfg["positive_threshold"])
    runs: dict[str, list] = {"popularity": [_fit_eval(pop, fit_df, test, pop, cfg, guard)]}
    runs["item_cf"] = [_fit_eval(ItemCF(**selected["item_cf"], block_size=cfg["item_cf"]["block_size"]),
                                 fit_df, test, pop, cfg, guard)]
    runs["two_tower"], artifacts = [], []
    for seed in cfg["seeds"]:
        params = {**selected["two_tower"], "seed": seed, "max_epochs": selected["two_tower_best_epoch"]}
        model = _two_tower(items, cfg, params)
        rec = _fit_eval(model, fit_df, test, pop, cfg, guard, on_epoch=lambda _: guard.check("test refit"))
        rec["seed"] = seed
        runs["two_tower"].append(rec)
        stem = f"{proto['name']}_seed{seed}"
        files = [art / f"{stem}.pt", art / f"{stem}_item_embeddings.npy", art / f"{stem}_user_ids.json",
                 art / f"{stem}_item_ids.json"]
        model.save(files[0])
        np.save(files[1], model.item_embeddings())
        model.users.save(files[2])
        model.items.save(files[3])
        artifacts += [_artifact(f, art) for f in files]
    per_user = art / f"{proto['name']}_test_per_user_recall.npz"
    arrays = {f"{name}_run{n}_at{m}": r["ranking"]["_per_user"][str(m)]
              for name, rs in runs.items() for n, r in enumerate(rs) for m in cfg["budgets"]}
    np.savez_compressed(per_user, users=np.array(runs["popularity"][0]["ranking"]["_per_user"]["users"]), **arrays)
    artifacts.append(_artifact(per_user, art))
    return {"fit_rows": len(fit_df), "test_rows": len(test), "models": aggregate(runs, cfg),
            "runs": {n: [_strip(r) for r in rs] for n, rs in runs.items()}, "artifacts": artifacts}


def aggregate(runs: dict[str, list], cfg: dict) -> dict:
    """Mean/std over seeds, bootstrap intervals over users (first seed) and paired differences."""
    bs = cfg["bootstrap"]
    out: dict = {}
    for name, rs in runs.items():
        entry: dict = {"n_runs": len(rs), "coverage": rs[0]["ranking"]["coverage"], "budgets": {},
                       "fit_seconds": [r["fit_seconds"] for r in rs], "eval_seconds": [r["eval_seconds"] for r in rs]}
        for m in map(str, cfg["budgets"]):
            first = rs[0]["ranking"]["budgets"][m]
            row: dict = {"headline_users": first["headline"]["n_users"],
                         "all_relevant_users": first["all_relevant"]["n_users"],
                         "short_lists": max(r["ranking"]["budgets"][m]["short_lists"] for r in rs)}
            for part in ("headline", "all_relevant"):
                for metric in ("macro_recall", "micro_recall"):
                    v = np.array([r["ranking"]["budgets"][m][part][metric] for r in rs])
                    row[f"{part}_{metric}_mean"], row[f"{part}_{metric}_std"] = float(v.mean()), float(v.std(ddof=0))
            for key in ("no_positive_item_share", "zero_score_share"):
                if key in first:
                    row[key] = float(np.mean([r["ranking"]["budgets"][m][key] for r in rs]))
            row["headline_macro_recall_ci95"] = bootstrap_ci(rs[0]["ranking"]["_per_user"][m], bs["n_boot"], bs["seed"])
            entry["budgets"][m] = row
        out[name] = entry
    paired = []
    for a, b in PAIRS:
        va, vb = runs[a][0]["ranking"]["_per_user"], runs[b][0]["ranking"]["_per_user"]
        assert va["users"] == vb["users"], "paired comparison requires identical evaluated users"
        paired.append({"a": a, "b": b, **{str(m): paired_bootstrap_diff(va[str(m)], vb[str(m)], bs["n_boot"], bs["seed"])
                                          for m in cfg["budgets"]}})
    out["_paired_comparisons"] = {"method": METHOD, "seed_used": "first seed of seeded models", "pairs": paired}
    return out


def run_experiment(interactions: pd.DataFrame, items: pd.DataFrame, cfg: dict, guard: ResourceGuard,
                   art: Path, result: dict) -> dict:
    """Run every protocol, writing into ``result["protocols"]`` as stages finish (kept if a gate stops the run).

    Raises:
        SanityGateFailed: the Two-Tower does not beat popularity on validation (test stays untouched).
    """
    protocols = result.setdefault("protocols", {})
    for key, proto in cfg["protocols"].items():
        log.info("=== validation %s ===", proto["name"])
        protocols[key] = {"validation": run_validation(interactions, items, cfg, proto, guard, art)}
    failed = [k for k, p in protocols.items() if not p["validation"]["sanity"]["passed"]]
    if failed:
        raise SanityGateFailed(f"Two-Tower not above popularity on validation in: {failed}")
    for key, proto in cfg["protocols"].items():
        log.info("=== test %s ===", proto["name"])
        protocols[key]["test"] = run_test(interactions, items, cfg, proto, protocols[key]["validation"]["selected"],
                                          guard, art)
    return result


def project_seconds(cfg: dict, epoch_seconds: float, tt_overhead: float, item_cf_seconds: float,
                    interval_seconds: float) -> dict:
    """Worst-case run time: every Two-Tower fit runs ``max_epochs`` and every grid extension is used."""
    n_protocols = len(cfg["protocols"])
    tuning = math.prod(len(v) for v in cfg["two_tower"]["grid"].values()) + len(cfg["two_tower"]["grid"])
    tt_fits = n_protocols * (tuning + 1 + len(cfg["seeds"]))
    icf_fits = n_protocols * (math.prod(len(v) for v in cfg["item_cf"]["grid"].values()) + len(cfg["item_cf"]["grid"]) + 1)
    intervals = n_protocols * len(cfg["budgets"]) * (len(MODELS) + len(PAIRS))
    seconds = (tt_fits * (cfg["two_tower"]["fixed"]["max_epochs"] * epoch_seconds + tt_overhead)
               + icf_fits * item_cf_seconds + intervals * interval_seconds)
    factor = cfg["gates"]["projection_safety_factor"]
    return {"two_tower_fits": tt_fits, "item_cf_fits": icf_fits, "bootstrap_intervals": intervals,
            "epoch_seconds": epoch_seconds, "two_tower_overhead_seconds": tt_overhead,
            "item_cf_fit_eval_seconds": item_cf_seconds, "interval_seconds": interval_seconds,
            "safety_factor": factor, "projected_hours_worst_case": seconds * factor / 3600}


def run_smoke(interactions: pd.DataFrame, items: pd.DataFrame, cfg: dict, guard: ResourceGuard) -> dict:
    """Largest grid model for a few epochs plus the largest Item-CF fit (train/validation only), then the gates."""
    proto = cfg["protocols"]["primary"]
    split, out = _split(interactions, proto)
    train, valid = split.train, split.valid
    pop = GlobalItemPopularity(cfg["positive_threshold"])
    popularity = _fit_eval(pop, train, valid, pop, cfg, guard)
    icf = _fit_eval(ItemCF(max(cfg["item_cf"]["grid"]["k_neighbors"]), 0, cfg["positive_threshold"],
                           cfg["item_cf"]["block_size"]), train, valid, pop, cfg, guard)
    grid = cfg["two_tower"]["grid"]
    params = {"dim": max(grid["dim"]), "temperature": grid["temperature"][len(grid["temperature"]) // 2],
              "lr": grid["lr"][0], "max_epochs": cfg["smoke"]["epochs"]}
    tt = _fit_eval(_two_tower(items, cfg, params), train, valid, pop, cfg, guard, valid=valid,
                   on_epoch=lambda _: guard.check("smoke epoch"))
    timing: dict = {}
    bs = cfg["bootstrap"]
    with timed(timing, "interval"):
        bootstrap_ci(tt["ranking"]["_per_user"][str(cfg["selection_budget"])], bs["n_boot"], bs["seed"])

    epochs = tt["convergence"]["epochs"]
    epoch_seconds = epochs[-1]["train_seconds"] + epochs[-1]["eval_seconds"]
    overhead = max(tt["fit_seconds"] - sum(e["train_seconds"] + e["eval_seconds"] for e in epochs), 0) + tt["eval_seconds"]
    projection = project_seconds(cfg, epoch_seconds, overhead, icf["fit_seconds"] + icf["eval_seconds"], timing["interval"])
    resources = guard.summary()
    g = cfg["gates"]
    gates = {"gpu_allocation_ok": resources["peak_gpu_allocated_gib"] <= g["max_gpu_alloc_gib"],
             "projected_time_ok": projection["projected_hours_worst_case"] <= g["max_total_hours"],
             "system_memory_ok": (resources["min_available_ram_gib"] is None or
                                  resources["min_available_ram_gib"] >= g["min_available_ram_gib"]) and
                                 (resources["min_available_commit_gib"] is None or
                                  resources["min_available_commit_gib"] >= g["min_available_commit_gib"])}
    out.update({"popularity": _strip(popularity), "item_cf": _strip(icf), "two_tower": _strip(tt),
                "in_batch_loss_reference_ln_batch": math.log(cfg["two_tower"]["fixed"]["batch_size"]),
                "projection": projection, "resources": resources, "gates": gates, "passed": all(gates.values())})
    return out


def render_tables(result: dict) -> str:
    """Markdown tables generated only from the result dictionary."""
    cfg = result["config"]
    git = result["provenance"]["git"]
    lines = [f"# Candidate recall: {cfg['experiment']} (run `{result['run_id']}`, config {result['config_fingerprint']})",
             "", f"Dataset {result['dataset']['version']}, archive sha256 `{result['dataset']['archive_sha256']}`. "
             f"Positive = rating >= {cfg['positive_threshold']}. Git commit {git['commit']}, clean tree: "
             f"{git['working_tree_clean']}; source tree sha256 "
             f"`{result['provenance']['source_manifest']['tree_sha256'][:16]}`. Macro recall over users; "
             "± = std over seeds (Two-Tower only); CI = 95% percentile bootstrap over users (first seed).", ""]
    names = {"popularity": "Global Item Popularity", "item_cf": "Item-CF (re-tuned)", "two_tower": "Two-Tower"}
    for pr in result["protocols"].values():
        v, t = pr["validation"], pr["test"]
        lines += [f"## Protocol: {v['protocol']['name']}", "", f"Split sizes {v['split_meta']['sizes']}.",
                  f"Selected on validation ({v['selection_criterion']}): `{v['selected']}`.",
                  f"Grid edges: `{v['grid_edges']}`.", f"Determinism repeat: `{v['determinism']}`.", ""]
        for part, title in (("headline", "headline (warm users, warm relevant items)"),
                            ("all_relevant", "all relevant items (cold users: popularity list; cold items unreachable)")):
            lines += [f"### Test candidate recall, {title}", "",
                      "| Model | M | users | macro recall | micro recall |" + (" macro 95% CI |" if part == "headline" else ""),
                      "|---|---|---|---|---|" + ("---|" if part == "headline" else "")]
            for name in MODELS:
                e = t["models"][name]
                for m, b in e["budgets"].items():
                    cell = lambda metric: f"{b[f'{part}_{metric}_mean']:.4f}" + (  # noqa: E731
                        f" ± {b[f'{part}_{metric}_std']:.4f}" if e["n_runs"] > 1 else "")
                    users = b["headline_users" if part == "headline" else "all_relevant_users"]
                    row = f"| {names[name]} | {m} | {users} | {cell('macro_recall')} | {cell('micro_recall')} |"
                    if part == "headline":
                        lo, hi = b["headline_macro_recall_ci95"]
                        row += f" [{lo:.4f}, {hi:.4f}] |"
                    lines.append(row)
            lines.append("")
        lines += ["### Paired bootstrap differences in macro recall (headline users)", "",
                  "| Difference | M | mean [95% CI] | excludes 0 |", "|---|---|---|---|"]
        for pair in t["models"]["_paired_comparisons"]["pairs"]:
            for m in map(str, cfg["budgets"]):
                d = pair[m]
                lines.append(f"| {names[pair['a']]} − {names[pair['b']]} | {m} | {d['mean_diff']:+.4f} "
                             f"[{d['ci_low']:+.4f}, {d['ci_high']:+.4f}] | {d['ci_excludes_zero']} |")
        c = t["models"]["two_tower"]["coverage"]
        lines += ["", "### Cold coverage of the test split (relative to train+valid)", "",
                  f"- Test rows {c['eval_rows']}; with cold user {c['rows_with_cold_user']}; with cold item {c['rows_with_cold_item']}.",
                  f"- Users with a relevant item {c['users_with_relevant']}; evaluated warm {c['users_evaluated']}; "
                  f"cold users on popularity {c['users_cold_fallback']}.",
                  f"- Relevant pairs {c['relevant_pairs_total']}; dropped for cold user "
                  f"{c['relevant_pairs_dropped_cold_user']}, cold item {c['relevant_pairs_dropped_cold_item']}.",
                  f"- Fit users without a positive {c['fit_users_without_positive']} (evaluated: "
                  f"{c['evaluated_users_without_fit_positive']}); fit items without a positive "
                  f"{c['fit_items_without_positive']} of {c['fit_items']}.", "",
                  "### Candidate-list diagnostics", "",
                  "| Model | M | share of slots on items without a fit positive | share of zero-score slots | short lists |",
                  "|---|---|---|---|---|"]
        for name in MODELS:
            for m, b in t["models"][name]["budgets"].items():
                z = f"{b['zero_score_share']:.4f}" if "zero_score_share" in b else "-"
                lines.append(f"| {names[name]} | {m} | {b['no_positive_item_share']:.4f} | {z} | {b['short_lists']} |")
        lines += ["", "### Validation grid (selection data)", "", "| Model | params | recall@100 | best epoch / run |",
                  "|---|---|---|---|"]
        for key, label in (("item_cf_grid", "Item-CF"), ("two_tower_grid", "Two-Tower")):
            for r in v[key]:
                c = r.get("convergence")
                epochs = f"{c['best_epoch']} / {c['n_epochs_run']}{' (max)' if c['hit_max_epochs'] else ''}" if c else "-"
                lines.append(f"| {label} | {r['grid_params']} | {r['score']:.4f} | {epochs} |")
        lines.append("")
    return "\n".join(lines)
