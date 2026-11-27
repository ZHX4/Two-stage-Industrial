"""Blocked sparse Item-CF must equal the dense Phase 3 reference (similarities and rankings)."""

import numpy as np
import pandas as pd
import pytest
from scipy import sparse

from recsys.data.schema import EVENT, ITEM, TIME, USER, VALUE
from recsys.models.baselines import ItemCF
from recsys.models.baselines.item_cf_reference import ItemCFDenseReference


def random_frame(n_users=80, n_items=60, per_user=15, seed=0):
    rng = np.random.default_rng(seed)
    rows = [(u, int(i), float(rng.integers(1, 6)), 1) for u in range(n_users)
            for i in rng.choice(n_items, per_user, replace=False)]
    return pd.DataFrame(rows, columns=[USER, ITEM, VALUE, TIME]).assign(**{EVENT: "rating"})


@pytest.mark.parametrize("k,shrink", [(1, 0.0), (5, 0.0), (10, 10.0), (200, 3.0)])
@pytest.mark.parametrize("block", [1, 7, 512])
def test_similarities_identical_to_dense_reference(k, shrink, block):
    df = random_frame()
    ref = ItemCFDenseReference(k, shrink).fit(df)
    new = ItemCF(k, shrink, block_size=block).fit(df)
    assert sparse.issparse(new._S)
    np.testing.assert_allclose(new._S.toarray(), ref._S, rtol=0, atol=1e-12)


@pytest.mark.parametrize("block", [1, 13, 4096])
def test_recommendations_identical_to_dense_reference(block):
    df = random_frame(seed=3)
    ref = ItemCFDenseReference(8, 5.0).fit(df)
    new = ItemCF(8, 5.0, block_size=block).fit(df)
    users = np.arange(len(ref.users))
    assert ref.recommend(users, 10) == new.recommend(users, 10)
    np.testing.assert_allclose(new.score(users), ref.score(users), rtol=0, atol=1e-12)


def test_storage_is_bounded_by_k_per_item_and_never_dense():
    df = random_frame(n_items=120)
    m = ItemCF(7, 1.0, block_size=16).fit(df)
    assert m._S.nnz <= 7 * len(m.items)
    assert (np.diff(m._S.indptr) <= 7).all()
    assert not hasattr(m, "_dense")


def test_hand_computed_similarity_and_shrinkage():
    df = pd.DataFrame([(1, 10, 5, 1), (1, 11, 5, 1), (2, 10, 4, 1), (2, 11, 4, 1), (3, 10, 5, 1), (3, 12, 5, 1)],
                      columns=[USER, ITEM, VALUE, TIME]).assign(**{EVENT: "rating"})
    ia, ib, ic = ItemCF(2, 0.0).fit(df).items.transform([10, 11, 12])
    m0, m1 = ItemCF(2, 0.0, block_size=1).fit(df), ItemCF(2, 10.0, block_size=2).fit(df)
    assert m0._S[ia, ib] == pytest.approx(2 / np.sqrt(3 * 2))
    assert m1._S[ia, ib] == pytest.approx(2 / (np.sqrt(6) + 10))
    assert m0._S[ia, ia] == 0 and m0._S[ib, ic] == 0


def test_seen_items_excluded_and_ties_deterministic():
    df = random_frame(seed=5)
    m = ItemCF(5, 0.0).fit(df)
    seen = {u: set(g[ITEM]) for u, g in df.groupby(USER)}
    for u_idx, rec in zip(range(len(m.users)), m.recommend(np.arange(len(m.users)), 10)):
        assert not set(rec) & seen[m.users.raw[u_idx]]
    assert m.recommend(np.arange(5), 10) == ItemCF(5, 0.0, block_size=3).fit(df).recommend(np.arange(5), 10)


def test_invalid_params():
    with pytest.raises(ValueError):
        ItemCF(0, 1.0)
    with pytest.raises(ValueError):
        ItemCF(5, 1.0, block_size=0)
