"""Biased matrix factorisation trained by regularised alternating least squares (ALS-WR style)."""

from __future__ import annotations

import numpy as np
from scipy import sparse

from recsys.data.schema import ITEM, USER
from recsys.models.baselines.base import Baseline
from recsys.preprocessing.mappings import UNKNOWN

RATING_MIN, RATING_MAX = 1.0, 5.0


def _als_half(ptr, idx, val, fixed_f, fixed_b, mu, reg, out_f, out_b) -> None:
    """Closed-form ridge update of one side (users or items) given the other side.

    For entity a with observed partners J: minimise
    ``sum_j (r_aj - mu - b_j - b_a - p_a . q_j)^2 + reg * |J| * (b_a^2 + |p_a|^2)``.
    """
    k = fixed_f.shape[1]
    for a in range(len(ptr) - 1):
        s, e = ptr[a], ptr[a + 1]
        if s == e:
            continue
        j = idx[s:e]
        X = np.empty((e - s, k + 1))
        X[:, 0] = 1.0
        X[:, 1:] = fixed_f[j]
        y = val[s:e] - mu - fixed_b[j]
        A = X.T @ X
        A[np.diag_indices_from(A)] += reg * (e - s)
        theta = np.linalg.solve(A, X.T @ y)
        out_b[a] = theta[0]
        out_f[a] = theta[1:]


class BiasedMF(Baseline):
    """``r_hat(u,i) = mu + b_u + b_i + p_u . q_i`` fitted on all explicit ratings (1-5).

    This is a documented SVD/FunkSVD-equivalent (same model, ALS instead of SGD, deterministic
    given the seed). ``n_factors = 0`` gives the bias-only model (reference/ablation).
    Ranking score = predicted rating. Cold users/items fall back to ``mu + b`` terms that exist.
    """

    name = "biased_mf"

    def __init__(self, n_factors: int = 32, reg: float = 0.1, n_iters: int = 15, seed: int = 42,
                 init_std: float = 0.1, patience: int = 0, min_delta: float = 1e-4) -> None:
        """Args:
            n_factors: latent dimension (>=0).
            reg: weighted L2 strength (multiplied by each entity's rating count).
            n_iters: maximum number of ALS sweeps (one sweep = update users then items).
            seed: RNG seed for the factor initialisation.
            init_std: std of the Gaussian initialisation.
            patience: early stopping on VALIDATION RMSE. Training stops after ``patience`` consecutive
                sweeps whose validation RMSE improved by less than ``min_delta`` over the best so far;
                the factors of the best sweep are restored. 0 disables early stopping. It only acts when
                a validation frame is passed to :meth:`fit`; test data is never involved.
            min_delta: minimum RMSE improvement that counts as progress.
        """
        if n_factors < 0 or reg < 0 or n_iters < 1 or patience < 0 or min_delta < 0:
            raise ValueError("invalid BiasedMF hyper-parameters")
        super().__init__(n_factors=n_factors, reg=reg, n_iters=n_iters, seed=seed, init_std=init_std,
                         patience=patience, min_delta=min_delta)
        self.k, self.reg, self.n_iters, self.seed, self.init_std = n_factors, reg, n_iters, seed, init_std
        self.patience, self.min_delta = patience, min_delta
        self.train_rmse_history: list[float] = []
        self.history: dict = {}
        self.sweep_callback = None   # optional diagnostic hook: callback(model, sweep_number)
        self._valid_frame = None

    def fit(self, train, valid=None) -> "BiasedMF":
        """Fit on ``train``; if ``valid`` is given, record per-sweep validation RMSE (and early-stop if enabled).

        ``valid`` rows whose user or item is absent from ``train`` are ignored for the stopping signal
        (warm pairs only). The validation frame is used for nothing else.
        """
        self._valid_frame = valid
        try:
            return super().fit(train)
        finally:
            self._valid_frame = None

    def _fit(self, u, i, r) -> None:
        nu, ni = len(self.users), len(self.items)
        rng = np.random.default_rng(self.seed)
        self.mu = float(r.mean())
        R = sparse.csr_matrix((r, (u, i)), shape=(nu, ni))
        Rt = R.T.tocsr()
        self.P = np.zeros((nu, self.k))
        self.Q = rng.normal(0.0, self.init_std, (ni, self.k))
        self.bu, self.bi = np.zeros(nu), np.zeros(ni)
        self.train_rmse_history = []
        valid_rmse: list[float] = []
        vu = vi = vr = None
        if self._valid_frame is not None:
            ku = self.users.transform(self._valid_frame[USER])
            ki = self.items.transform(self._valid_frame[ITEM])
            warm = (ku != UNKNOWN) & (ki != UNKNOWN)
            vu, vi = ku[warm], ki[warm]
            vr = self._valid_frame["value"].to_numpy(float)[warm]
        best, best_sweep, bad, snapshot, stopped = np.inf, 0, 0, None, False
        for sweep in range(1, self.n_iters + 1):
            _als_half(R.indptr, R.indices, R.data, self.Q, self.bi, self.mu, self.reg, self.P, self.bu)
            _als_half(Rt.indptr, Rt.indices, Rt.data, self.P, self.bu, self.mu, self.reg, self.Q, self.bi)
            pred = self.mu + self.bu[u] + self.bi[i] + np.einsum("nk,nk->n", self.P[u], self.Q[i])
            self.train_rmse_history.append(float(np.sqrt(np.mean((pred - r) ** 2))))
            if vu is not None:
                vp = np.clip(self.mu + self.bu[vu] + self.bi[vi] + np.einsum("nk,nk->n", self.P[vu], self.Q[vi]),
                             RATING_MIN, RATING_MAX)
                valid_rmse.append(float(np.sqrt(np.mean((vp - vr) ** 2))))
                if valid_rmse[-1] < best - self.min_delta:
                    bad = 0
                else:
                    bad += 1
                if valid_rmse[-1] < best:           # keep the best sweep regardless of delta
                    best, best_sweep = valid_rmse[-1], sweep
                    if self.patience > 0:
                        snapshot = (self.P.copy(), self.Q.copy(), self.bu.copy(), self.bi.copy())
            if self.sweep_callback is not None:
                self.sweep_callback(self, sweep)
            if self.patience > 0 and vu is not None and bad >= self.patience:
                stopped = True
                break
        if snapshot is not None and stopped:
            self.P, self.Q, self.bu, self.bi = snapshot
        n_run = len(self.train_rmse_history)
        self.history = {
            "train_rmse": self.train_rmse_history, "valid_rmse": valid_rmse, "n_sweeps_run": n_run,
            "best_sweep": best_sweep if vu is not None else n_run, "stopped_early": stopped,
            "hit_max_sweeps": (not stopped) and n_run == self.n_iters,
            "patience": self.patience, "min_delta": self.min_delta, "max_sweeps": self.n_iters,
            "criterion": "validation RMSE on warm pairs (test data never used)",
            "best_valid_rmse": best if vu is not None else None,
        }

    def score(self, user_idx: np.ndarray) -> np.ndarray:
        """Predicted ratings for all items (unclipped, so ranking keeps full resolution)."""
        return self.mu + self.bu[user_idx][:, None] + self.bi[None, :] + self.P[user_idx] @ self.Q.T

    def predict(self, raw_users, raw_items) -> tuple[np.ndarray, np.ndarray]:
        """Predict ratings for (user, item) pairs, clipped to [1, 5].

        Returns:
            ``(predictions, warm_mask)`` where ``warm_mask`` is True when both ids were in the fit data;
            otherwise the unknown side's terms are dropped (fallback to ``mu`` + the known bias).
        """
        ui = self.users.transform(raw_users)
        ii = self.items.transform(raw_items)
        ku, ki = ui != UNKNOWN, ii != UNKNOWN
        pred = np.full(len(ui), self.mu)
        pred[ku] += self.bu[ui[ku]]
        pred[ki] += self.bi[ii[ki]]
        both = ku & ki
        pred[both] += np.einsum("nk,nk->n", self.P[ui[both]], self.Q[ii[both]])
        return np.clip(pred, RATING_MIN, RATING_MAX), both
