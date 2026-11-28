"""Two-Tower: histories (leakage), loss, towers, cold handling, determinism, candidates and checkpoints."""

import math

import numpy as np
import pandas as pd
import pytest

torch = pytest.importorskip("torch")

from recsys.data.schema import EVENT, ITEM, TIME, USER, VALUE  # noqa: E402
from recsys.models.two_tower import Towers, TwoTower, positive_histories, sampled_softmax_loss  # noqa: E402

ITEMS = pd.DataFrame({ITEM: np.arange(40), "genres": ["A" if i < 20 else "B|C" for i in range(40)]})


def _frames(seed: int = 0):
    """Two user groups with disjoint tastes; item 38 only ever gets low ratings; user 99 only rates low."""
    rng = np.random.default_rng(seed)
    train, valid = [], []
    for u in range(60):
        pool = np.arange(0, 19) if u % 2 == 0 else np.arange(19, 38)
        picked = rng.choice(pool, 12, replace=False)
        for t, i in enumerate(picked[:9]):
            train.append((u, int(i), 5.0, 100 + t))
        for t, i in enumerate(picked[9:]):
            valid.append((u, int(i), 5.0, 1000 + t))
    train += [(0, 38, 1.0, 500), (99, 1, 2.0, 100), (99, 2, 1.0, 101)]
    cols = [USER, ITEM, VALUE, TIME]
    return tuple(pd.DataFrame(r, columns=cols).assign(**{EVENT: "rating"}) for r in (train, valid))


def _model(**kw):
    base = dict(dim=8, lr=0.02, batch_size=64, dropout=0.0, history=5, max_epochs=5, budgets=(5, 10),
                selection_budget=5, device="cpu", seed=1)
    return TwoTower(ITEMS, **{**base, **kw})


def test_histories_are_strictly_earlier_truncated_and_padded():
    u = np.array([1, 0, 0, 0, 0])
    i = np.array([7, 3, 1, 2, 4])
    t = np.array([5, 20, 10, 10, 30])
    users, items, train_hist, user_hist = positive_histories(u, i, t, n_users=3, n=2, pad=9)
    assert users.tolist() == [0, 0, 0, 0, 1] and items.tolist() == [1, 2, 3, 4, 7]
    # the two rows tied at t=10 see nothing (never each other); later rows see only earlier ones, last 2
    assert train_hist.tolist() == [[9, 9], [9, 9], [1, 2], [2, 3], [9, 9]]
    assert user_hist.tolist() == [[3, 4], [9, 7], [9, 9]]
    assert not any(item in row for item, row in zip(items, train_hist.tolist()))


def test_histories_never_contain_a_same_or_later_timestamp():
    rng = np.random.default_rng(3)
    u, t = rng.integers(0, 8, 300), rng.integers(0, 20, 300)
    i = np.arange(300)  # unique item per row so each history entry identifies its row
    time_of = dict(zip(i.tolist(), t.tolist()))
    user_of = dict(zip(i.tolist(), u.tolist()))
    users, items, hist, _ = positive_histories(u, i, t, 8, 4, pad=300)
    for user, item, row in zip(users, items, hist):
        earlier = int(((u == user) & (t < time_of[item])).sum())
        got = [x for x in row.tolist() if x != 300]
        assert len(got) == min(4, earlier)
        assert all(user_of[x] == user and time_of[x] < time_of[item] for x in got)


def test_loss_matches_hand_computation_with_logq_and_mask():
    u = torch.tensor([[1.0, 0.0], [0.0, 1.0], [1.0, 0.0]])
    v = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.6, 0.8]])
    log_q = torch.log(torch.tensor([0.5, 0.25, 0.25]))
    mask = torch.zeros(3, 3, dtype=torch.bool)
    mask[0, 2] = True                       # column 2 is a known positive of row 0 -> removed
    mask.fill_diagonal_(True)               # the target itself must never be removed
    got = sampled_softmax_loss(u, v, log_q, mask, temperature=0.5)
    want = 0.0
    for b in range(3):
        logits = [float(u[b] @ v[c]) / 0.5 - float(log_q[c]) for c in range(3)]
        keep = [c for c in range(3) if c == b or not mask[b, c]]
        want += -logits[b] + math.log(sum(math.exp(logits[c]) for c in keep))
    assert got.item() == pytest.approx(want / 3, rel=1e-6)


def test_tower_outputs_are_unit_vectors_and_padding_is_ignored():
    torch.manual_seed(0)
    net = Towers(n_users=3, n_items=5, n_genres=2, dim=4, dropout=0.0).eval()
    users = torch.tensor([0, 1])
    short = net.user(users, torch.tensor([[1, 2], [5, 5]]))
    padded = net.user(users, torch.tensor([[5, 5, 1, 2], [5, 5, 5, 5]]))
    assert torch.allclose(short, padded) and torch.allclose(short.norm(dim=1), torch.ones(2))
    with torch.no_grad():
        net.item_emb.weight[5] += 100.0     # the padding row must have no influence
    assert torch.allclose(short, net.user(users, torch.tensor([[1, 2], [5, 5]])))
    items = net.item(torch.tensor([0, 1, 2]), torch.ones(3, 2), torch.tensor([1.0, 0.0, 0.0]))
    assert items.shape == (3, 4) and torch.allclose(items.norm(dim=1), torch.ones(3))
    assert torch.allclose(items[1], items[2])   # no positive -> id ignored, genres only


def test_fit_learns_and_candidates_are_valid_and_nested():
    train, valid = _frames()
    m = _model(max_epochs=30, patience=0).fit(train, valid)
    losses = [e["train_loss"] for e in m.history["epochs"]]
    assert losses[-1] < losses[0]
    assert m.history["epochs"][m.history["best_epoch"] - 1]["valid_recall@10"] > 0.8  # two clear taste groups
    users = m.user_index(list(range(60)))
    long, short = m.recommend(users, 10), m.recommend(users, 5)
    for user, a, b in zip(range(60), long, short):
        assert len(a) == len(set(a)) == 10 and a[:5] == b
        assert not set(a) & set(train.loc[train[USER] == user, ITEM])


def test_cold_handling_inside_the_fit_data():
    train, _ = _frames()
    m = _model(max_epochs=1).fit(train)
    assert m.users_without_positive[m.user_index([99])[0]] and m.users_without_positive.sum() == 1
    idx = m.user_index([99])
    popular = np.argsort(-m.item_positive_counts, kind="stable")
    seen = {1, 2}
    want = [i for i in m.item_ids[popular].tolist() if i not in seen][:10]
    assert m.recommend(idx, 10)[0] == want
    column = m.items.transform([38])[0]
    assert m.item_positive_counts[column] == 0 and float(m._has_pos[column]) == 0.0
    assert m.items.transform([39])[0] == -1  # item absent from the fit data is not in the candidate universe


def test_same_seed_same_model_and_validation_never_changes_weights():
    train, valid = _frames()
    a = _model(patience=0).fit(train, valid)
    b = _model(patience=0).fit(train)                       # no validation frame at all
    c = _model(patience=0).fit(train, valid.assign(value=1.0 + (valid[ITEM] % 2) * 4))
    losses = lambda m: [e["train_loss"] for e in m.history["epochs"]]  # noqa: E731
    assert losses(a) == losses(b) == losses(c)           # validation rows never reach training
    last = _model(max_epochs=a.history["best_epoch"]).fit(train)
    assert np.array_equal(a.item_embeddings(), last.item_embeddings())  # restored best = refit for best_epoch
    d = _model(patience=0, seed=2).fit(train)
    assert not np.array_equal(b.item_embeddings(), d.item_embeddings())


def test_early_stopping_stops_and_reports():
    train, valid = _frames()
    m = _model(max_epochs=40, patience=2, min_delta=1.0).fit(train, valid)  # nothing improves by 1.0 after epoch 1
    assert m.history["stopped_early"] and m.history["n_epochs_run"] == 3 and m.history["best_epoch"] == 1


def test_checkpoint_roundtrip_and_mapping_mismatch(tmp_path):
    train, _ = _frames()
    m = _model(max_epochs=2).fit(train)
    m.save(tmp_path / "m.pt")
    again = TwoTower(ITEMS, **m.params, device="cpu").load(tmp_path / "m.pt", train)
    users = m.user_index(list(range(60)))
    assert again.recommend(users, 10) == m.recommend(users, 10)
    with pytest.raises(ValueError, match="mapping"):
        TwoTower(ITEMS, **m.params, device="cpu").load(tmp_path / "m.pt", train[train[USER] != 3])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="needs CUDA")
def test_cuda_training_is_deterministic_with_the_same_seed():
    train, _ = _frames()
    a, b = (_model(device="cuda", dropout=0.2, max_epochs=4).fit(train) for _ in range(2))
    assert np.array_equal(a.item_embeddings(), b.item_embeddings())
