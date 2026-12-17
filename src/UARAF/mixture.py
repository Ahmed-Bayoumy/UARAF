# SPDX-License-Identifier: GPL-3.0-or-later
# Uncertainty-Aware Relative Adequacy Framework (UARAF)
# Copyright (C) Ahmed H. Bayoumy
"""Stacked Gaussian-mixture predictive of a relative inadequacy.

`InadequacyMixture` models one inadequacy (one source pair, one response):
members are fitted on the standardized inadequacy, each member's uncertainty
is rescaled on its exact LOO residuals (Gneiting et al. 2007), and the member
weights maximize the LOO log score of the mixture (stacking of predictive
distributions, Yao et al. 2018).

`EdgeModel` groups the mixtures of all responses of one source pair and
couples them with a Gaussian copula fitted on the LOO probability integral
transforms, shrunk toward independence (Ledoit & Wolf 2004).
"""
from __future__ import annotations

from collections.abc import Sequence

import numpy as np
from scipy.spatial.distance import cdist
from scipy.special import ndtr, ndtri

from .members import Member, make_member

__all__ = ["EdgeModel", "InadequacyMixture"]


def _norm_pdf(z):
    return np.exp(-0.5 * z * z) / np.sqrt(2.0 * np.pi)


class InadequacyMixture:
    """Stacked mixture of surrogate members for one inadequacy.

    Args:
        members: short names of the members ('gp', 'tps', 'bpoly', 'nn').
        weight_floor: minimum stacking weight of a fitted member.
        scale_clip: bounds of the per-member uncertainty scale.
        sigma_floor: absolute std added (in quadrature) to every component.
        constant_tol: relative spread below which the inadequacy is treated
            as a constant offset with zero uncertainty.
    """

    def __init__(self, members: Sequence[str] = ("gp", "tps", "bpoly"),
                 weight_floor: float = 0.02, scale_clip: tuple[float, float] = (0.3, 10.0),
                 sigma_floor: float = 0.0, constant_tol: float = 1e-12):
        self.member_names = list(members)
        self.weight_floor = weight_floor
        self.scale_clip = scale_clip
        self.sigma_floor = float(sigma_floor)
        self.constant_tol = constant_tol
        self._members: dict[str, Member] = {m: make_member(m) for m in self.member_names}
        self.fitted: list[str] = []
        self.weights = np.zeros(0)
        self.scales = np.zeros(0)
        self.constant = False
        self.n_fits = 0

    # ------------------------------------------------------------------ fit
    def fit(self, X: np.ndarray, delta: np.ndarray, optimize: bool | None = None) -> InadequacyMixture:
        """Fit on unit-cube inputs X (n, d) and inadequacy values delta (n,)."""
        X = np.asarray(X, float)
        delta = np.asarray(delta, float)
        n, d = X.shape
        self.X = X
        self.n = n
        self.mean = float(np.mean(delta)) if n else 0.0
        spread = float(np.std(delta)) if n else 0.0
        scale_ref = max(1.0, float(np.max(np.abs(delta)))) if n else 1.0
        self.constant = n < 2 or spread <= self.constant_tol * scale_ref
        self._const_sd = 0.0
        self.std = spread if not self.constant else 1.0
        self.fitted, self._loo = [], {}
        if n >= 2:
            nn = cdist(X, X) + np.diag(np.full(n, np.inf))
            self.h = float(np.median(nn.min(axis=1)))
        else:
            self.h = 1.0
        self.n_fits += 1
        if self.constant:
            self.weights = np.zeros(0)
            self.scales = np.zeros(0)
            return self
        y = (delta - self.mean) / self.std
        self._targets = y
        if optimize is None:
            optimize = n < 4 * d or self.n_fits % 5 == 1
        for name, member in self._members.items():
            try:
                ok = member.fit(X, y, optimize=optimize)
            except (np.linalg.LinAlgError, ValueError, FloatingPointError):
                ok = False
            if ok:
                mu, sd = member.loo()
                if np.all(np.isfinite(mu)) and np.all(np.isfinite(sd)) and np.all(sd > 0):
                    self.fitted.append(name)
                    self._loo[name] = (mu, sd)
        if not self.fitted:
            # no member qualifies: fall back to a constant offset with the data spread
            self.constant = True
            self._const_sd = spread
            self.weights = np.zeros(0)
            self.scales = np.zeros(0)
            return self
        z2 = [np.mean(((y - mu) / sd) ** 2) for mu, sd in (self._loo[m] for m in self.fitted)]
        self.scales = np.sqrt(np.clip(z2, self.scale_clip[0] ** 2, self.scale_clip[1] ** 2))
        self.weights = self._stack(y)
        return self

    def _stack(self, y: np.ndarray, max_iter: int = 500, tol: float = 1e-8) -> np.ndarray:
        M = len(self.fitted)
        if M == 1:
            return np.ones(1)
        P = np.empty((len(y), M))
        for j, m in enumerate(self.fitted):
            mu, sd = self._loo[m]
            s = sd * self.scales[j]
            P[:, j] = _norm_pdf((y - mu) / s) / s
        P = np.maximum(P, 1e-300)
        w = np.full(M, 1.0 / M)
        floor = min(self.weight_floor, 1.0 / M)
        for _ in range(max_iter):
            R = P * w
            R /= R.sum(axis=1, keepdims=True)
            # weights = floor + (1 - M floor) * EM responsibilities: sums to 1, all >= floor
            w_new = floor + (1.0 - M * floor) * R.mean(axis=0)
            if np.max(np.abs(w_new - w)) < tol:
                w = w_new
                break
            w = w_new
        return w

    # -------------------------------------------------------------- predict
    def components(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Weights (M,), means (n, M) and stds (n, M) in physical units."""
        X = np.atleast_2d(np.asarray(X, float))
        n = X.shape[0]
        if self.constant:
            sd = getattr(self, "_const_sd", 0.0)
            return np.ones(1), np.full((n, 1), self.mean), np.full((n, 1), sd)
        mus, sds = [], []
        for j, m in enumerate(self.fitted):
            mu, sd = self._members[m].predict(X)
            mus.append(self.mean + self.std * mu)
            sds.append(np.hypot(self.std * self.scales[j] * sd, self.sigma_floor))
        return self.weights, np.column_stack(mus), np.column_stack(sds)

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Mixture mean and standard deviation at X."""
        w, mu, sd = self.components(X)
        m = mu @ w
        var = (sd ** 2 + mu ** 2) @ w - m ** 2
        return m, np.sqrt(np.maximum(var, 0.0))

    def member_means(self, X: np.ndarray) -> dict[str, np.ndarray]:
        """Physical-unit mean of each fitted member alone."""
        _, mu, _ = self.components(X)
        if self.constant:
            return {}
        return {m: mu[:, j] for j, m in enumerate(self.fitted)}

    def cdf(self, X: np.ndarray, y: np.ndarray) -> np.ndarray:
        """Mixture CDF at values y (shape (n, ...)) for the n points X."""
        w, mu, sd = self.components(X)
        y = np.asarray(y, float)
        extra = (1,) * (y.ndim - 1)
        mu = mu.reshape(mu.shape[0], *extra, -1)
        sd = sd.reshape(sd.shape[0], *extra, -1)
        with np.errstate(divide="ignore", invalid="ignore"):
            z = (y[..., None] - mu) / sd
            Phi = np.where(sd > 0, ndtr(z), (y[..., None] >= mu).astype(float))
        return Phi @ w

    def ppf(self, X: np.ndarray, U: np.ndarray, grid: int = 512, newton: int = 4) -> np.ndarray:
        """Mixture quantiles: U has shape (n, N) for the n points X.

        The CDF is tabulated on a grid spanning +-9 component stds; each
        quantile starts from the bracketing grid cell (linear interpolation)
        and is refined by Newton steps kept inside the bracket.
        """
        X = np.atleast_2d(np.asarray(X, float))
        U = np.atleast_2d(np.asarray(U, float))
        w, mu, sd = self.components(X)
        if np.all(sd == 0):
            return np.broadcast_to(mu @ w, (U.shape[1], X.shape[0])).T.copy()
        out = np.empty_like(U)
        sdp = np.maximum(sd, 1e-300)
        for i in range(X.shape[0]):
            m, s_ = mu[i], sdp[i]
            g = np.linspace((m - 9.0 * s_).min(), (m + 9.0 * s_).max(), grid)
            Fg = ndtr((g[:, None] - m) / s_) @ w
            Fg = np.maximum.accumulate(Fg)
            u = np.clip(U[i], Fg[0], Fg[-1])
            k = np.clip(np.searchsorted(Fg, u, side="left"), 1, grid - 1)
            lo, hi = g[k - 1], g[k]
            Flo, Fhi = Fg[k - 1], Fg[k]
            dF = Fhi - Flo
            t = np.where(dF > 0, (u - Flo) / np.where(dF > 0, dF, 1.0), 0.5)
            x = lo + t * (hi - lo)
            for _ in range(newton):
                z = (x[:, None] - m) / s_
                r = ndtr(z) @ w - u
                pdf = (np.exp(-0.5 * z * z) / (np.sqrt(2 * np.pi) * s_)) @ w
                lo = np.where(r < 0, x, lo)
                hi = np.where(r > 0, x, hi)
                step = np.where(pdf > 0, x - r / np.where(pdf > 0, pdf, 1.0), 0.5 * (lo + hi))
                x = np.where((step >= lo) & (step <= hi), step, 0.5 * (lo + hi))
            out[i] = x
        return out

    def loo_pit(self) -> np.ndarray | None:
        """LOO probability integral transform of every training point."""
        if self.constant or not self.fitted:
            return None
        F = np.zeros(self.n)
        for j, m in enumerate(self.fitted):
            mu, sd = self._loo[m]
            F += self.weights[j] * ndtr((self._targets - mu) / (sd * self.scales[j]))
        return F

    def nearest_distance(self, X: np.ndarray) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, float))
        if self.n == 0:
            return np.full(X.shape[0], np.inf)
        return cdist(X, self.X).min(axis=1)


class EdgeModel:
    """Inadequacy models of one canonical source pair (a, b), all responses.

    The inadequacy is delta_ab = y_a - y_b. Responses of the same pair are
    coupled by a Gaussian copula on the LOO normal scores.
    """

    def __init__(self, a: str, b: str, outputs: Sequence[str], members: Sequence[str],
                 weight_floor: float = 0.02, scale_clip=(0.3, 10.0),
                 sigma_floor: dict[str, float] | None = None):
        self.a, self.b = a, b
        self.outputs = list(outputs)
        sigma_floor = sigma_floor or {}
        self.mixtures: dict[str, InadequacyMixture] = {
            q: InadequacyMixture(members, weight_floor, scale_clip, sigma_floor.get(q, 0.0))
            for q in self.outputs}
        self.chol = np.eye(len(self.outputs))
        self.n_points = 0

    def fit(self, data: dict[str, tuple[np.ndarray, np.ndarray]]):
        """data[q] = (X_unit, delta) on the same rows for every response."""
        for q in self.outputs:
            X, d = data[q]
            mix = self.mixtures[q]
            mix.fit(X, d)
        self.n_points = max(len(data[q][1]) for q in self.outputs)
        self._fit_copula(data)
        return self

    def _fit_copula(self, data):
        R = len(self.outputs)
        self.chol = np.eye(R)
        if R < 2:
            return
        lens = {len(data[q][1]) for q in self.outputs}
        if len(lens) != 1:
            return
        n = lens.pop()
        Z = np.zeros((n, R))
        active = np.zeros(R, bool)
        for j, q in enumerate(self.outputs):
            pit = self.mixtures[q].loo_pit()
            if pit is not None and len(pit) == n:
                Z[:, j] = ndtri(np.clip(pit, 1e-6, 1 - 1e-6))
                active[j] = True
        if active.sum() < 2 or n < 3:
            return
        C = np.eye(R)
        idx = np.flatnonzero(active)
        Ca = np.corrcoef(Z[:, idx].T)
        if not np.all(np.isfinite(Ca)):
            return
        lam = float(np.clip((R + 1) / n, 0.05, 1.0))
        Ca = (1 - lam) * Ca + lam * np.eye(len(idx))
        Ca = np.clip(Ca, -0.999, 0.999)
        np.fill_diagonal(Ca, 1.0)
        C[np.ix_(idx, idx)] = Ca
        try:
            self.chol = np.linalg.cholesky(C)
        except np.linalg.LinAlgError:
            self.chol = np.eye(R)

    def correlate(self, U: np.ndarray) -> np.ndarray:
        """Map independent uniforms (N, R) to copula-correlated uniforms."""
        Z = ndtri(np.clip(U, 1e-12, 1 - 1e-12))
        return ndtr(Z @ self.chol.T)
