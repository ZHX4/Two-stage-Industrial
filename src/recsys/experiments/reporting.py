"""Render result JSON into Markdown comparison tables (numbers only come from the result dict)."""

from __future__ import annotations

LABELS = {"random": "Random (sanity floor)", "popularity": "Global Item Popularity", "item_cf": "Item-CF (tuned)",
          "biased_mf_rmse_tuned": "Biased MF (RMSE-tuned)", "biased_mf_ndcg_tuned": "Biased MF (nDCG-tuned)"}
ORDER = ["random", "popularity", "item_cf", "biased_mf_rmse_tuned", "biased_mf_ndcg_tuned"]


def _pm(mean: float, std: float, n: int) -> str:
    return f"{mean:.4f} ± {std:.4f}" if n > 1 else f"{mean:.4f}"


def _ci(d: dict) -> str:
    return f"{d['mean_diff']:+.4f} [{d['ci_low']:+.4f}, {d['ci_high']:+.4f}]"


def render_tables(result: dict) -> str:
    """Return the full Markdown report for all protocols in ``result``."""
    k = result["config"]["k"]
    g = result.get("provenance", {}).get("git", {})
    L = [f"# Baseline results: {result['config']['experiment']} (run `{result.get('run_id', 'n/a')}`, config {result['config_fingerprint']})", "",
         f"Dataset {result['dataset']['version']}, archive sha256 `{result['dataset']['archive_sha256']}`. "
         f"K={k}, positive = rating >= {result['config']['positive_threshold']}. "
         f"Git: commit {g.get('commit')}, branch {g.get('branch')}, working tree clean: {g.get('working_tree_clean')}; "
         f"source tree sha256 `{result.get('provenance', {}).get('source_manifest', {}).get('tree_sha256', 'n/a')[:16]}`. "
         "± = std over seeds (only for seeded models); CI = 95% percentile bootstrap over users (first seed).", ""]
    for key, pr in result["protocols"].items():
        t = pr["test"]
        pc = t["_paired_comparisons"]
        sm = pr["split_meta"]
        L += [f"## Protocol: {pr['protocol']['name']}", "",
              f"Split sizes: {sm['sizes']}; tied (user,timestamp)/timestamp groups shared across partitions: {pr['tied_groups_across_partitions']}.", ""]
        if "actual_ratios" in sm:
            L.append(f"Realised ratios {[round(x, 4) for x in sm['actual_ratios']]} (target {sm.get('target_ratios', sm.get('requested_ratios'))}).")
        if sm.get("tie_safe"):
            L.append(f"Tie-safe deviations: users split {sm['users_split']}; train-only (< 3 distinct timestamps) "
                     f"{sm['users_train_only_fewer_than_3_distinct_timestamps']}; users with any part off by > 5 pp: "
                     f"{sm['users_with_any_part_deviating_over_5pp']}; mean per-user |deviation| "
                     f"{ {a: round(b, 4) for a, b in sm['per_user_abs_fraction_deviation_mean'].items()} }; max "
                     f"{ {a: round(b, 4) for a, b in sm['per_user_abs_fraction_deviation_max'].items()} }.")
        L += ["", "**Selected on validation only** "
              f"(`{pr['selection_criteria']}`): `{pr['selected']}`. Selected at grid edge: `{pr['selected_at_grid_edge']}`.", "",
              f"### Test ranking, headline (warm users, warm relevant items; {t['popularity']['headline_users']} evaluated users)", "",
              f"| Model | Recall@{k} | nDCG@{k} | nDCG 95% CI | ΔnDCG vs Item-CF [95% CI] |", "|---|---|---|---|---|"]
        others = {d["a"]: d for d in pc["others_vs_item_cf"]}
        for m in ORDER:
            e = t[m]
            ds = _ci(others[m]["ndcg"]) if m in others else "-"
            L.append(f"| {LABELS[m]} | {_pm(e['headline_recall_mean'], e['headline_recall_std'], e['n_runs'])} | "
                     f"{_pm(e['headline_ndcg_mean'], e['headline_ndcg_std'], e['n_runs'])} | "
                     f"[{e['headline_ndcg_ci95'][0]:.4f}, {e['headline_ndcg_ci95'][1]:.4f}] | {ds} |")
        p = pc["primary"]
        L += ["", f"### Paired bootstrap: Item-CF minus Popularity ({p['n_users']} evaluated users)", "",
              f"Method: {pc['method']}. Resamples: {pc['n_boot']}; seed {pc['seed']}; confidence {pc['confidence']:.0%}.", "",
              "| Metric | Item-CF − Popularity [95% CI] | CI excludes 0 |", "|---|---|---|",
              f"| Recall@{k} | {_ci(p['recall'])} | {p['recall']['ci_excludes_zero']} |",
              f"| nDCG@{k} | {_ci(p['ndcg'])} | {p['ndcg']['ci_excludes_zero']} |", "",
              "### Test ranking, all relevant items (cold users get popularity fallback; cold items unreachable)", "",
              f"| Model | Recall@{k} | nDCG@{k} |", "|---|---|---|"]
        for m in ORDER:
            e = t[m]
            L.append(f"| {LABELS[m]} | {_pm(e['all_relevant_recall_mean'], e['all_relevant_recall_std'], e['n_runs'])} | "
                     f"{_pm(e['all_relevant_ndcg_mean'], e['all_relevant_ndcg_std'], e['n_runs'])} |")
        c = t["popularity"]["coverage"]
        L += ["", "### Cold-start coverage of the test set (relative to the fit data)", "",
              f"- Test rows: {c['eval_rows']}; rows with a cold user: {c['rows_with_cold_user']}; rows with a cold item: {c['rows_with_cold_item']}.",
              f"- Users with >=1 relevant test item: {c['users_with_relevant']}; evaluated warm: {c['users_evaluated']}; cold users served by fallback: {c['users_cold_fallback']}.",
              f"- Relevant pairs: {c['relevant_pairs_total']}; dropped from headline for cold user: {c['relevant_pairs_dropped_cold_user']}, for cold item: {c['relevant_pairs_dropped_cold_item']}.", "",
              "### Test rating prediction (RMSE/MAE; ratings 1-5; predictions clipped to [1,5])", "",
              "| Model | RMSE warm | MAE warm | RMSE all rows | MAE all rows |", "|---|---|---|---|---|"]
        ref = pr["test_reference_rating"]
        L.append(f"| Global mean (reference) | - | - | {ref['rmse_all_rows']:.4f} | {ref['mae_all_rows']:.4f} |")
        for m in ("biased_mf_rmse_tuned", "biased_mf_ndcg_tuned"):
            e = t[m]
            n = e["n_runs"]
            L.append(f"| {LABELS[m]} | {_pm(e['rmse_warm_mean'], e['rmse_warm_std'], n)} | {_pm(e['mae_warm_mean'], e['mae_warm_std'], n)} | "
                     f"{_pm(e['rmse_all_rows_mean'], e['rmse_all_rows_std'], n)} | {_pm(e['mae_all_rows_mean'], e['mae_all_rows_std'], n)} |")
        L += ["", "Popularity, Item-CF and Random do not predict ratings (RMSE/MAE not applicable).", "",
              "### Biased MF convergence of the selected configurations (validation stage, seed 42)", "",
              "| Selection | factors | reg | sweeps run | best sweep | stopped early | hit max sweeps | train RMSE @best | valid RMSE @best |", "|---|---|---|---|---|---|---|---|---|"]
        for name, sel in (("RMSE-tuned", "biased_mf_rmse"), ("nDCG-tuned", "biased_mf_ndcg")):
            prm = pr["selected"][sel]
            cv = next(r["convergence"] for r in pr["valid"]["biased_mf_grid"]
                      if r["params"]["n_factors"] == prm["n_factors"] and r["params"]["reg"] == prm["reg"])
            b = cv["best_sweep"]
            L.append(f"| {name} | {prm['n_factors']} | {prm['reg']} | {cv['n_sweeps_run']} | {b} | {cv['stopped_early']} | {cv['hit_max_sweeps']} | "
                     f"{cv['train_rmse'][b - 1]:.4f} | {cv['valid_rmse'][b - 1]:.4f} |")
        L += ["", "Validation nDCG@10 vs sweep for the selected configurations (diagnostic, validation data only): "]
        for name, pts in pr["mf_ndcg_curves"].items():
            L.append(f"- {name}: " + ", ".join(f"s{p_['sweep']}={p_['valid_ndcg']:.4f}" for p_ in pts))
        L += ["", "### Runtime and memory (single process, CPU, test stage)", "",
              "| Model | fit s (mean) | eval s (mean, incl. scoring) | cumulative peak RSS MiB (whole process so far) |", "|---|---|---|---|"]
        for m in ORDER:
            e = t[m]
            L.append(f"| {LABELS[m]} | {sum(e['fit_seconds'])/len(e['fit_seconds']):.1f} | "
                     f"{sum(e['eval_seconds'])/len(e['eval_seconds']):.1f} | {e['peak_rss_mb_cumulative']:.0f} |")
        L += ["", "### Validation grids (headline nDCG; MF rows use early stopping on validation RMSE)", "",
              "| Model | params | val Recall | val nDCG | val RMSE (warm) | best sweep / run |", "|---|---|---|---|---|---|"]
        for r in pr["valid"]["item_cf_grid"]:
            h = r["ranking"]["headline"]
            L.append(f"| Item-CF | k={r['params']['k_neighbors']}, shrink={r['params']['shrink']} | {h['recall']:.4f} | {h['ndcg']:.4f} | - | - |")
        for r in pr["valid"]["biased_mf_grid"]:
            h, c = r["ranking"]["headline"], r["convergence"]
            L.append(f"| Biased MF | f={r['params']['n_factors']}, reg={r['params']['reg']} | {h['recall']:.4f} | {h['ndcg']:.4f} | "
                     f"{r['rating']['rmse_warm']:.4f} | {c['best_sweep']} / {c['n_sweeps_run']}{' (max)' if c['hit_max_sweeps'] else ''} |")
        L.append("")
    return "\n".join(L)
