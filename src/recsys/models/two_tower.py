"""Two-Tower retrieval model (Stage 1, Phase 4). Design: ``docs/PHASE4_PLAN.md``.

* User tower: user-id embedding + masked mean of the item-id embeddings of the user's last N positive items.
* Item tower: item-id embedding + genre multi-hot. Both towers end in an L2-normalised vector, so the
  inner product is the cosine similarity (a later FAISS index must use inner product on these vectors).
* Loss: in-batch sampled softmax with logQ popularity correction; known positives are masked. In-batch items
  are ASSUMED non-relevant (decision Q08); they are not confirmed negatives.
* History during training holds only positives with a timestamp STRICTLY earlier than the target.

Cold handling inside the fit data (users/items absent from the fit data are the caller's responsibility,
see ``recsys.experiments.retrieval``):

* item without a training positive: its id embedding is replaced by zero (never trained), genres only;
* user without a training positive: ranked by positive-interaction popularity instead of the user tower.

Both sets are computed from the fit data only. The candidate universe is every item of the fit data, as for
the classical baselines, and fit-data items are excluded per user by the inherited :meth:`recommend`.
"""

from __future__ import annotations

import logging
import os
import time
from typing import Callable

os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG", ":4096:8")  # must be set before CUDA starts (determinism)

import numpy as np  # noqa: E402
import pandas as pd  # noqa: E402
import torch  # noqa: E402
from torch import nn  # noqa: E402
from torch.nn import functional as F  # noqa: E402

from recsys.data.schema import ITEM, TIME  # noqa: E402
from recsys.evaluation.ground_truth import warm_relevant_items  # noqa: E402
from recsys.evaluation.metrics import macro_candidate_recall  # noqa: E402
from recsys.models.baselines.base import Baseline  # noqa: E402

log = logging.getLogger(__name__)
EMBEDDING_INIT_STD = 0.1


def positive_histories(u: np.ndarray, i: np.ndarray, t: np.ndarray, n_users: int, n: int,
                       pad: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Build training and inference histories from POSITIVE interactions only.

    Args:
        u, i, t: user index, item index and timestamp of every positive fit interaction (any order).
        n_users: number of users in the mapping.
        n: history length.
        pad: index used for empty slots.

    Returns:
        ``(users, items, train_hist, user_hist)``: the positives sorted by (user, time, item);
        ``train_hist[r]`` holds the last ``n`` items of the same user with a timestamp strictly earlier than
        row ``r``; ``user_hist[user]`` holds the last ``n`` positives of each user.
    """
    if len(u) == 0:
        raise ValueError("no positive interactions to train on")
    order = np.lexsort((i, t, u))
    u, i, t = u[order], i[order].astype(np.int32), t[order]
    row = np.arange(len(u))
    new_user = np.r_[True, u[1:] != u[:-1]]
    new_group = new_user | np.r_[True, t[1:] != t[:-1]]
    user_start = np.maximum.accumulate(np.where(new_user, row, 0))
    group_start = np.maximum.accumulate(np.where(new_group, row, 0))

    def window(end: np.ndarray, start: np.ndarray) -> np.ndarray:
        idx = end.astype(np.int32)[:, None] + np.arange(-n, 0, dtype=np.int32)  # the n positions before `end`
        valid = idx >= start[:, None]
        return np.where(valid, i[np.maximum(idx, 0)], np.int32(pad))

    counts = np.bincount(u, minlength=n_users)
    ends = np.cumsum(counts)
    return u, i, window(group_start, user_start), window(ends, ends - counts)


def sampled_softmax_loss(u: torch.Tensor, v: torch.Tensor, log_q: torch.Tensor, positive_mask: torch.Tensor,
                         temperature: float) -> torch.Tensor:
    """In-batch softmax: row b's target is column b.

    Args:
        u, v: ``(B, d)`` user and item vectors of the batch.
        log_q: ``(B,)`` log sampling probability of each column's item (subtracted from the logits).
        positive_mask: ``(B, B)`` True where column item c is a known positive of row user b; such
            off-diagonal entries are removed from the softmax.
        temperature: softmax temperature.
    """
    logits = u @ v.T / temperature - log_q[None, :]
    target = torch.arange(len(u), device=u.device)
    off_diagonal = positive_mask & (target[:, None] != target[None, :])
    return F.cross_entropy(logits.masked_fill(off_diagonal, float("-inf")), target)


def _mlp(n_in: int, dim: int, dropout: float) -> nn.Sequential:
    return nn.Sequential(nn.Linear(n_in, 2 * dim), nn.ReLU(), nn.Dropout(dropout), nn.Linear(2 * dim, dim))


class Towers(nn.Module):
    """The two encoders. Item index ``n_items`` is the padding slot of histories (always masked)."""

    def __init__(self, n_users: int, n_items: int, n_genres: int, dim: int, dropout: float) -> None:
        super().__init__()
        self.pad = n_items
        self.user_emb = nn.Embedding(n_users, dim)
        self.item_emb = nn.Embedding(n_items + 1, dim)
        for e in (self.user_emb, self.item_emb):
            nn.init.normal_(e.weight, std=EMBEDDING_INIT_STD)
        self.user_mlp = _mlp(2 * dim, dim, dropout)
        self.item_mlp = _mlp(dim + n_genres, dim, dropout)

    def user(self, users: torch.Tensor, history: torch.Tensor) -> torch.Tensor:
        """Unit user vectors from ids and padded histories (an empty history contributes zeros)."""
        mask = (history != self.pad).unsqueeze(-1)
        mean = (self.item_emb(history) * mask).sum(1) / mask.sum(1).clamp(min=1)
        return F.normalize(self.user_mlp(torch.cat([self.user_emb(users), mean], 1)), dim=1)

    def item(self, items: torch.Tensor, genres: torch.Tensor, has_positive: torch.Tensor) -> torch.Tensor:
        """Unit item vectors; the id embedding is zeroed for items without a training positive."""
        ids = self.item_emb(items) * has_positive[:, None]
        return F.normalize(self.item_mlp(torch.cat([ids, genres], 1)), dim=1)


class TwoTower(Baseline):
    """Two-Tower retriever with the same fit/score/recommend interface as the classical baselines."""

    name = "two_tower"

    def __init__(self, item_metadata: pd.DataFrame, dim: int = 64, temperature: float = 0.1, lr: float = 1e-3,
                 weight_decay: float = 1e-5, batch_size: int = 2048, dropout: float = 0.1, history: int = 50,
                 max_epochs: int = 50, patience: int = 5, min_delta: float = 1e-4, seed: int = 42,
                 threshold: float = 4.0, selection_budget: int = 100, budgets: tuple = (100, 200, 500),
                 device: str | None = None, deterministic: bool = True) -> None:
        """Args:
            item_metadata: item table with ``item_id`` and pipe-separated ``genres`` (static metadata).
            history: number of most recent positives pooled by the user tower.
            patience, min_delta: early stopping on validation macro candidate recall at ``selection_budget``
                (only when :meth:`fit` receives a validation frame; patience 0 disables stopping).
            max_epochs: epoch limit; the exact number of epochs when no validation frame is given.
        """
        if min(dim, batch_size, history, max_epochs) < 1 or temperature <= 0 or lr <= 0 or patience < 0:
            raise ValueError("invalid TwoTower hyper-parameters")
        if selection_budget not in budgets:
            raise ValueError("selection_budget must be one of the budgets")
        hp = dict(dim=dim, temperature=temperature, lr=lr, weight_decay=weight_decay, batch_size=batch_size,
                  dropout=dropout, history=history, max_epochs=max_epochs, patience=patience, min_delta=min_delta,
                  seed=seed, threshold=threshold, selection_budget=selection_budget, budgets=list(budgets),
                  deterministic=deterministic)
        super().__init__(**hp)
        self.hp, self.item_metadata = hp, item_metadata
        self.device = torch.device(device or ("cuda" if torch.cuda.is_available() else "cpu"))
        self.history: dict = {}
        self._valid = self._frame = self._on_epoch = None
        self._train_weights = True

    # -- fitting ---------------------------------------------------------------------------
    def fit(self, train: pd.DataFrame, valid: pd.DataFrame | None = None,
            on_epoch: Callable[[dict], None] | None = None) -> "TwoTower":
        """Fit mappings, histories and weights on ``train``; ``valid`` is used for early stopping only."""
        self._frame, self._valid, self._on_epoch = train, valid, on_epoch
        try:
            return super().fit(train)
        finally:
            self._frame = self._valid = self._on_epoch = None

    def _fit(self, u: np.ndarray, i: np.ndarray, r: np.ndarray) -> None:
        self._prepare(u, i, r)
        if self._train_weights:
            self._train_loop()
            self._encode()

    def _prepare(self, u: np.ndarray, i: np.ndarray, r: np.ndarray) -> None:
        hp, dev = self.hp, self.device
        torch.manual_seed(hp["seed"])
        torch.use_deterministic_algorithms(hp["deterministic"])
        nu, ni = len(self.users), len(self.items)
        pos = r >= hp["threshold"]
        times = self._frame[TIME].to_numpy()
        pu, pi, train_hist, user_hist = positive_histories(u[pos], i[pos], times[pos], nu, hp["history"], ni)

        genres = self.item_metadata.set_index(ITEM)["genres"]
        vocabulary = sorted({g for s in genres for g in s.split("|")})
        column = {g: n for n, g in enumerate(vocabulary)}
        matrix = np.zeros((ni, len(vocabulary)), np.float32)
        for row, raw in enumerate(self.items.raw.tolist()):
            for g in genres.loc[raw].split("|"):  # KeyError: an item without metadata is an error
                matrix[row, column[g]] = 1.0

        self.item_positive_counts = np.bincount(pi, minlength=ni).astype(float)
        self.users_without_positive = np.bincount(pu, minlength=nu) == 0
        has_pos = self.item_positive_counts > 0
        log_q = np.zeros(ni, np.float32)  # items without a positive never appear as a batch column
        log_q[has_pos] = np.log(self.item_positive_counts[has_pos] / len(pi))

        t = lambda a, dtype=None: torch.as_tensor(np.ascontiguousarray(a), dtype=dtype, device=dev)  # noqa: E731
        self._pos_users, self._pos_items = t(pu, torch.int64), t(pi, torch.int64)
        self._train_hist, self._user_hist = t(train_hist), t(user_hist)
        self._genres, self._has_pos = t(matrix), t(has_pos, torch.float32)
        self._log_q = t(log_q)
        self._known = torch.zeros((nu, ni), dtype=torch.bool, device=dev)
        self._known[self._pos_users, self._pos_items] = True
        self.net = Towers(nu, ni, len(vocabulary), hp["dim"], hp["dropout"]).to(dev)
        self._user_vecs = self._item_vecs = None

    def _train_loop(self) -> None:
        hp = self.hp
        valid = self._valid
        if valid is not None:
            truth, _ = warm_relevant_items(self._frame, valid, hp["threshold"])
            if not truth:
                raise ValueError("validation frame has no warm relevant item")
        generator = torch.Generator().manual_seed(hp["seed"])
        optimiser = torch.optim.AdamW(self.net.parameters(), lr=hp["lr"], weight_decay=hp["weight_decay"])
        n, batch = len(self._pos_users), hp["batch_size"]
        key = f"valid_recall@{hp['selection_budget']}"
        best, best_epoch, bad, state, stopped, epochs = -np.inf, 0, 0, None, False, []
        for epoch in range(1, hp["max_epochs"] + 1):
            start = time.perf_counter()
            self.net.train()
            order = torch.randperm(n, generator=generator).to(self.device)
            total = torch.zeros((), device=self.device)
            for s in range(0, n, batch):
                b = order[s:s + batch]
                users, items = self._pos_users[b], self._pos_items[b]
                loss = sampled_softmax_loss(
                    self.net.user(users, self._train_hist[b]),
                    self.net.item(items, self._genres[items], self._has_pos[items]),
                    self._log_q[items], self._known[users[:, None], items[None, :]], hp["temperature"])
                optimiser.zero_grad(set_to_none=True)
                loss.backward()
                optimiser.step()
                total += loss.detach() * len(b)
            mean_loss = float(total) / n
            if not np.isfinite(mean_loss):
                raise FloatingPointError(f"non-finite training loss at epoch {epoch}")
            record = {"epoch": epoch, "train_loss": mean_loss, "train_seconds": time.perf_counter() - start}
            if valid is not None:
                start = time.perf_counter()
                self._encode()
                record.update(self._valid_recall(truth))
                record["eval_seconds"] = time.perf_counter() - start
                if record[key] > best + hp["min_delta"]:
                    best, best_epoch, bad = record[key], epoch, 0
                    state = {k: v.detach().clone() for k, v in self.net.state_dict().items()}
                else:
                    bad += 1
            epochs.append(record)
            log.info("two_tower %s", {k: round(v, 5) if isinstance(v, float) else v for k, v in record.items()})
            if self._on_epoch:
                self._on_epoch(record)
            if valid is not None and hp["patience"] and bad >= hp["patience"]:
                stopped = True
                break
        if state is not None:
            self.net.load_state_dict(state)
        self.history = {"epochs": epochs, "best_epoch": best_epoch or len(epochs), "n_epochs_run": len(epochs),
                        "stopped_early": stopped, "hit_max_epochs": not stopped and len(epochs) == hp["max_epochs"]}

    def _valid_recall(self, truth: dict) -> dict:
        users = sorted(truth)
        index = self.user_index(users)
        budgets = self.hp["budgets"]
        lists: dict = {}
        for s in range(0, len(users), 1024):
            lists.update(zip(users[s:s + 1024], self.recommend(index[s:s + 1024], max(budgets))))
        return {f"valid_recall@{m}": macro_candidate_recall({u: c[:m] for u, c in lists.items()}, truth)["macro_recall"]
                for m in budgets}

    # -- inference -------------------------------------------------------------------------
    @torch.no_grad()
    def _encode(self, batch: int = 4096) -> None:
        self.net.eval()
        items = torch.arange(len(self.items), device=self.device)
        self._item_vecs = self.net.item(items, self._genres, self._has_pos)
        users = torch.arange(len(self.users), device=self.device)
        self._user_vecs = torch.cat([self.net.user(users[s:s + batch], self._user_hist[s:s + batch])
                                     for s in range(0, len(users), batch)])

    def score(self, user_idx: np.ndarray) -> np.ndarray:
        """Cosine similarities; users without a training positive get positive-popularity scores instead."""
        idx = np.asarray(user_idx)
        scores = (self._user_vecs[torch.as_tensor(idx, device=self.device)] @ self._item_vecs.T).cpu().numpy()
        scores = scores.astype(float)
        scores[self.users_without_positive[idx]] = self.item_positive_counts
        return scores

    def item_embeddings(self) -> np.ndarray:
        """``(n_items, d)`` unit item vectors aligned with :attr:`item_ids`."""
        return self._item_vecs.cpu().numpy()

    # -- persistence -----------------------------------------------------------------------
    def save(self, path) -> None:
        """Write weights, hyper-parameters and raw id order."""
        torch.save({"state": {k: v.cpu() for k, v in self.net.state_dict().items()}, "params": self.params,
                    "users": self.users.raw.tolist(), "items": self.items.raw.tolist()}, path)

    def load(self, path, fit_df: pd.DataFrame) -> "TwoTower":
        """Rebuild mappings/histories from the same ``fit_df`` and load saved weights (no training).

        Raises:
            ValueError: the checkpoint's id order does not match ``fit_df``.
        """
        self._train_weights = False
        try:
            self.fit(fit_df)
        finally:
            self._train_weights = True
        ck = torch.load(path, map_location=self.device, weights_only=True)
        if ck["users"] != self.users.raw.tolist() or ck["items"] != self.items.raw.tolist():
            raise ValueError("checkpoint id mapping does not match the fit data")
        self.net.load_state_dict(ck["state"])
        self._encode()
        return self
