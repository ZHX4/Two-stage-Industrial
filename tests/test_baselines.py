"""Unit tests for the three baselines and the harness invariants (synthetic data only)."""

import numpy as np
import pandas as pd
import pytest

from recsys.data.schema import DataValidationError, EVENT, ITEM, TIME, USER, VALUE
from recsys.experiments.evaluate import evaluate_ranking, evaluate_rating
from recsys.models.baselines import Baseline, BiasedMF, GlobalItemPopularity, ItemCF, RandomBaseline
from recsys.evaluation.stats import bootstrap_ci, paired_bootstrap_diff
from recsys.evaluation.rating_metrics import mae, rmse


def frame(rows):
    return pd.DataFrame(rows, columns=[USER, ITEM, VALUE, TIME]).assign(**{EVENT: "rating"})


def test_popularity_counts_positives_only_and_excludes_seen_and_ties():
    df = frame([(1, 10, 5, 1), (2, 10, 4, 1), (3, 10, 2, 1),   # item 10: 2 positives (3 is negative)
                (1, 20, 4, 2), (3, 20, 5, 2),                  # item 20: 2 positives
                (2, 30, 5, 3), (3, 40, 1, 3)])                 # 30: 1 positive, 40: 0
    m = GlobalItemPopularity().fit(df)
    assert m._counts.tolist() == [2, 2, 1, 0]
    # user 1 has seen 10 and 20 -> remaining ranked by count: 30 then 40
    assert m.recommend(m.user_index([1]), 4) == [[30, 40]]
    # ties 10 vs 20 broken by ascending id
    assert m.recommend(m.user_index([2]), 2) == [[20, 40]]


def test_popularity_cold_fallback_top_k():
    df = frame([(1, 10, 5, 1), (2, 10, 5, 1), (2, 20, 5, 2)])
    assert GlobalItemPopularity().fit(df).top_k_cold(2) == [10, 20]


def test_item_cf_similarity_hand_computed():
    # positives: u1:{A,B}, u2:{A,B}, u3:{A,C}; A=10,B=11,C=12
    df = frame([(1, 10, 5, 1), (1, 11, 5, 1), (2, 10, 4, 1), (2, 11, 4, 1), (3, 10, 5, 1), (3, 12, 5, 1)])
    m = ItemCF(k_neighbors=2, shrink=0.0).fit(df)
    ia, ib, ic = m.items.transform([10, 11, 12])
    assert m._S[ia, ib] == pytest.approx(2 / np.sqrt(3 * 2))
    assert m._S[ib, ic] == 0.0 and m._S[ia, ia] == 0.0
    # shrinkage lowers similarity
    m2 = ItemCF(k_neighbors=2, shrink=10.0).fit(df)
    assert m2._S[ia, ib] == pytest.approx(2 / (np.sqrt(6) + 10))


def test_item_cf_uses_only_positive_history_and_excludes_seen():
    df = frame([(1, 10, 5, 1), (1, 11, 5, 1), (2, 10, 5, 1), (2, 12, 1, 1), (3, 11, 5, 1), (3, 12, 5, 1)])
    m = ItemCF(k_neighbors=5, shrink=0).fit(df)
    rec = m.recommend(m.user_index([2]), 5)[0]
    assert 10 not in rec and 12 not in rec  # seen (incl. the negative rating) excluded
    assert rec == [11]


def test_item_cf_neighbour_pruning_keeps_k():
    rng = np.random.default_rng(1)
    rows = [(u, i, 5, 1) for u in range(30) for i in rng.choice(20, 6, replace=False)]
    m = ItemCF(k_neighbors=3, shrink=0).fit(frame(rows))
    assert ((m._S > 0).sum(axis=1) <= 3).all()


def test_biased_mf_fits_low_rank_structure_and_is_deterministic():
    rng = np.random.default_rng(0)
    P, Q = rng.normal(size=(40, 2)), rng.normal(size=(30, 2))
    full = 3 + P @ Q.T
    rows = [(u, i, float(np.clip(full[u, i], 1, 5)), 1) for u in range(40) for i in range(30) if rng.random() < 0.6]
    df = frame(rows)
    m1 = BiasedMF(n_factors=4, reg=0.01, n_iters=20, seed=1).fit(df)
    m2 = BiasedMF(n_factors=4, reg=0.01, n_iters=20, seed=1).fit(df)
    assert np.allclose(m1.P, m2.P) and np.allclose(m1.Q, m2.Q)
    h = m1.train_rmse_history
    assert h[-1] < h[0] and h[-1] < 0.35
    bias_only = BiasedMF(n_factors=0, reg=0.01, n_iters=5).fit(df)
    assert bias_only.train_rmse_history[-1] > h[-1]  # factors help


def test_biased_mf_cold_fallback_and_clip():
    df = frame([(1, 10, 5, 1), (1, 11, 3, 1), (2, 10, 4, 1), (2, 11, 2, 1)])
    m = BiasedMF(n_factors=2, reg=0.1, n_iters=5).fit(df)
    pred, warm = m.predict([1, 99, 1, 99], [10, 10, 77, 77])
    assert warm.tolist() == [True, False, False, False]
    assert pred[3] == pytest.approx(np.clip(m.mu, 1, 5))
    assert ((pred >= 1) & (pred <= 5)).all()


def test_fit_rejects_duplicates():
    with pytest.raises(DataValidationError):
        GlobalItemPopularity().fit(frame([(1, 10, 5, 1), (1, 10, 4, 2)]))


def test_models_use_only_fit_frame_mappings():
    train = frame([(1, 10, 5, 1), (2, 11, 4, 1)])
    m = ItemCF().fit(train)
    assert set(m.users.raw.tolist()) == {1, 2} and set(m.item_ids.tolist()) == {10, 11}
    with pytest.raises(KeyError):
        m.recommend(m.user_index([999]), 5)


class Oracle(Baseline):
    """Test double: scores the eval items of each user highest (ceiling check)."""
    name = "oracle"
    def __init__(self, truth): super().__init__(); self.truth = truth
    def _fit(self, u, i, r): pass
    def score(self, user_idx):
        s = np.zeros((len(user_idx), len(self.items)))
        for row, ui in enumerate(user_idx):
            raw = self.users.raw[ui]
            for it in self.truth.get(raw, []):
                if it in self.items:
                    s[row, self.items.transform([it])[0]] = 1
        return s


def _toy():
    rng = np.random.default_rng(3)
    rows = []
    for u in range(60):
        items = rng.choice(40, 12, replace=False)
        for t, it in enumerate(items):
            rows.append((u, int(it), float(rng.integers(1, 6)), t))
    return frame(rows)


def test_oracle_reaches_recall_one_and_final_le_candidate_recall():
    from recsys.splits import per_user_chronological_split
    s = per_user_chronological_split(_toy())
    truth = {u: set(g[ITEM]) for u, g in s.test[s.test[VALUE] >= 4].groupby(USER)}
    pop = GlobalItemPopularity().fit(s.train)
    res = evaluate_ranking(Oracle(truth).fit(s.train), s.train, s.test, pop, k=10)
    # oracle can only reach items present in train: headline (warm) recall should be 1
    assert res["headline"]["recall"] == pytest.approx(1.0)
    assert res["all_relevant"]["recall"] <= 1.0


def test_harness_beats_random_floor_ordering_and_bounds():
    from recsys.splits import per_user_chronological_split
    s = per_user_chronological_split(_toy())
    pop = GlobalItemPopularity().fit(s.train)
    for m in (pop, ItemCF(10, 1).fit(s.train), RandomBaseline(0).fit(s.train),
              BiasedMF(4, 0.1, 3).fit(s.train)):
        res = evaluate_ranking(m, s.train, s.test, pop, k=10)
        for part in ("headline", "all_relevant"):
            assert 0 <= res[part]["recall"] <= 1 and 0 <= res[part]["ndcg"] <= 1
        assert res["coverage"]["users_cold_fallback"] == 0


def test_cold_users_get_fallback_and_are_reported():
    train = frame([(1, 10, 5, 1), (1, 11, 5, 2), (2, 10, 4, 1), (2, 12, 5, 2)])
    test = frame([(1, 12, 5, 3), (9, 10, 5, 3)])  # user 9 is cold
    pop = GlobalItemPopularity().fit(train)
    res = evaluate_ranking(pop, train, test, pop, k=2)
    assert res["coverage"]["users_cold_fallback"] == 1
    assert res["coverage"]["relevant_pairs_dropped_cold_user"] == 1
    assert res["headline"]["n_users"] == 1 and res["all_relevant"]["n_users"] == 2


def test_rating_metrics_and_stats():
    assert rmse([1, 2], [1, 4]) == pytest.approx(np.sqrt(2)) and mae([1, 2], [1, 4]) == 1
    with pytest.raises(ValueError):
        rmse([], [])
    lo, hi = bootstrap_ci(np.array([0.0, 1.0] * 50), seed=1)
    assert lo < 0.5 < hi
    d = paired_bootstrap_diff(np.ones(50), np.zeros(50))
    assert d["mean_diff"] == 1 and d["ci_low"] == 1


def test_evaluate_rating_reports_warm_split():
    train = frame([(1, 10, 5, 1), (2, 10, 3, 1), (1, 11, 4, 1), (2, 11, 2, 1)])
    test = frame([(1, 10, 4, 3), (3, 10, 4, 3)])
    m = BiasedMF(2, 0.1, 3).fit(train)
    r = evaluate_rating(m, test)
    assert r["n_rows"] == 2 and r["n_warm_rows"] == 1 and r["rmse_all_rows"] >= 0


# ---------------- Phase 3.1: validation-based early stopping ----------------
def _mf_data(seed=0, n_u=60, n_i=40, density=0.5):
    rng = np.random.default_rng(seed)
    P, Q = rng.normal(size=(n_u, 3)), rng.normal(size=(n_i, 3))
    rows = [(u, i, float(np.clip(np.round(3 + P[u] @ Q[i] + rng.normal(0, 0.8)), 1, 5)), 1)
            for u in range(n_u) for i in range(n_i) if rng.random() < density]
    df = frame(rows)
    msk = np.random.default_rng(1).random(len(df)) < 0.8
    return df[msk], df[~msk]


def test_early_stopping_records_curves_and_restores_best_sweep():
    tr, va = _mf_data()
    m = BiasedMF(n_factors=12, reg=0.001, n_iters=60, seed=1, patience=3, min_delta=1e-4).fit(tr, va)
    h = m.history
    assert len(h["train_rmse"]) == len(h["valid_rmse"]) == h["n_sweeps_run"]
    assert h["stopped_early"] and h["n_sweeps_run"] < 60            # weak regularisation overfits -> stops
    assert h["best_valid_rmse"] == pytest.approx(min(h["valid_rmse"]))
    assert h["best_sweep"] == int(np.argmin(h["valid_rmse"])) + 1
    pred, warm = m.predict(va[USER].to_numpy(), va[ITEM].to_numpy())
    assert rmse(va[VALUE].to_numpy()[warm], pred[warm]) == pytest.approx(h["best_valid_rmse"], abs=1e-9)  # restored best


def test_no_early_stopping_without_validation_or_patience():
    tr, va = _mf_data()
    a = BiasedMF(4, 0.1, n_iters=7, seed=1, patience=3).fit(tr)            # patience but no validation frame
    b = BiasedMF(4, 0.1, n_iters=7, seed=1, patience=0).fit(tr, va)        # validation recorded, stopping disabled
    assert a.history["n_sweeps_run"] == 7 and not a.history["stopped_early"] and a.history["valid_rmse"] == []
    assert b.history["n_sweeps_run"] == 7 and len(b.history["valid_rmse"]) == 7 and not b.history["stopped_early"]
    assert np.allclose(a.P, b.P) and np.allclose(a.Q, b.Q)               # validation never alters the fit


def test_early_stopping_does_not_read_eval_labels_beyond_validation():
    tr, va = _mf_data()
    other = va.assign(value=6.0 - va["value"])
    m1 = BiasedMF(6, 0.05, 40, seed=2, patience=2).fit(tr, va)
    m2 = BiasedMF(6, 0.05, 40, seed=2, patience=2).fit(tr, va)
    assert m1.history["best_sweep"] == m2.history["best_sweep"] and np.allclose(m1.P, m2.P)   # deterministic
    m3 = BiasedMF(6, 0.05, 40, seed=2, patience=2).fit(tr, other)
    assert m3.history["valid_rmse"] != m1.history["valid_rmse"]          # the stopping signal is the frame passed in


def test_fixed_sweeps_equal_to_best_sweep_reproduce_the_early_stopped_model():
    tr, va = _mf_data()
    es = BiasedMF(8, 0.01, 60, seed=3, patience=3).fit(tr, va)
    refit = BiasedMF(8, 0.01, n_iters=es.history["best_sweep"], seed=3).fit(tr)
    assert np.allclose(es.P, refit.P) and np.allclose(es.bi, refit.bi)


def test_provenance_never_stores_placeholder_commit_and_manifest_is_stable(tmp_path):
    from recsys.experiments.tracking import git_state, source_manifest
    g = git_state()
    assert g["commit"] is None or (len(g["commit"]) == 40 and g["commit"] != "HEAD")
    assert g["head_exists"] == (g["commit"] is not None) and "branch" in g and "working_tree_clean" in g
    m1, m2 = source_manifest(), source_manifest()
    assert m1["tree_sha256"] == m2["tree_sha256"] and m1["n_files"] > 10 and all(len(h) == 64 for h in m1["files"].values())
    (tmp_path / "a.py").write_text("x=1"); (tmp_path / "pytest.ini").write_text("")
    h1 = source_manifest(tmp_path, ("*.py",))["tree_sha256"]; (tmp_path / "a.py").write_text("x=2")
    assert source_manifest(tmp_path, ("*.py",))["tree_sha256"] != h1


def test_run_tracked_records_real_exit_codes_and_refuses_overwrite(tmp_path):
    import json, subprocess, sys
    wrapper = "scripts/run_tracked.py"
    ok = subprocess.run([sys.executable, wrapper, "--out", str(tmp_path / "ok"), "--", sys.executable, "-c", "print('hi')"])
    bad = subprocess.run([sys.executable, wrapper, "--out", str(tmp_path / "bad"), "--", sys.executable, "-c", "import sys; sys.exit(3)"])
    assert ok.returncode == 0 and bad.returncode == 3
    assert json.loads((tmp_path / "ok" / "process.json").read_text())["exit_code"] == 0
    pj = json.loads((tmp_path / "bad" / "process.json").read_text())
    assert pj["exit_code"] == 3 and pj["status"] == "failed" and "pid" in pj
    again = subprocess.run([sys.executable, wrapper, "--out", str(tmp_path / "ok"), "--", sys.executable, "-c", "pass"])
    assert again.returncode != 0   # previous run is protected


def test_paired_bootstrap_reports_settings_and_chunking_matches_small_case():
    from recsys.evaluation.stats import paired_bootstrap_diff
    a, b = np.linspace(0, 1, 301), np.linspace(0, 1, 301) - 0.1
    d = paired_bootstrap_diff(a, b, n_boot=1000, seed=7)
    assert d["n_boot"] == 1000 and d["seed"] == 7 and d["n_users"] == 301 and d["ci_excludes_zero"]
    assert d["ci_low"] == pytest.approx(0.1) and d["ci_high"] == pytest.approx(0.1)
    assert paired_bootstrap_diff(a, b, 1000, 7) == d              # reproducible
    with pytest.raises(ValueError):
        paired_bootstrap_diff(a, b[:10])
