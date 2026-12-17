# SPDX-License-Identifier: GPL-3.0-or-later
# Uncertainty-Aware Relative Adequacy Framework (UARAF)
# Copyright (C) Ahmed H. Bayoumy
"""Surrogate members of the inadequacy mixture.

Every member works on inputs scaled to the unit cube and on a standardized
target. It returns a Gaussian predictive (mean, std) and an exact
leave-one-out (LOO) predictive for each training point, which is used for
recalibration and stacking without holding data out.

Members:
    GaussianProcess   Matern-5/2 GP with MAP hyperparameters
                      (Rasmussen & Williams 2006; LOO: their Eq. 5.12).
    BayesianPolynomial  evidence-maximized Bayesian linear regression on
                      polynomial features (MacKay 1992; Bishop 2006).
    ThinPlateSpline   thin-plate radial basis interpolant (Duchon 1977) with
                      Rippa's LOO residuals (Rippa 1999) and a distance-based
                      uncertainty model fitted on them.
    NNEnsemble        optional deep ensemble (Lakshminarayanan et al. 2017),
                      held-out predictive by K-fold cross-validation.
"""
from __future__ import annotations

import numpy as np
from scipy.linalg import cho_factor, cho_solve, solve_triangular
from scipy.optimize import minimize, minimize_scalar
from scipy.spatial.distance import cdist

__all__ = [
    "BayesianPolynomial",
    "GaussianProcess",
    "Member",
    "NNEnsemble",
    "ThinPlateSpline",
    "make_member",
]

_SQ5 = np.sqrt(5.0)
_LOG2PI = np.log(2.0 * np.pi)


class Member:
    """Interface of a mixture member."""

    name: str = "member"

    def min_points(self, d: int) -> int:
        raise NotImplementedError

    def fit(self, X: np.ndarray, y: np.ndarray, optimize: bool = True) -> bool:
        """Fit on unit-cube inputs and a standardized target; False on failure."""
        raise NotImplementedError

    def predict(self, X: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Predictive mean and standard deviation at X."""
        raise NotImplementedError

    def loo(self) -> tuple[np.ndarray, np.ndarray]:
        """Held-out predictive mean and std of every training point."""
        raise NotImplementedError


# --------------------------------------------------------------------------- GP
class GaussianProcess(Member):
    """Zero-mean GP with Matern-5/2 kernel and Gaussian noise.

    The kernel is isotropic while n < 2 d, with one lengthscale per input
    otherwise. Hyperparameters maximize the log posterior with weak log-normal
    priors: log l ~ N(log(0.4 sqrt d), 1), log sf2 ~ N(0, 1),
    log sn2 ~ N(log 1e-3, 3^2).
    """

    name = "gp"

    def __init__(self, max_opt_points: int = 250, n_restarts: int = 3):
        self.max_opt_points = max_opt_points
        self.n_restarts = n_restarts
        self._theta: np.ndarray | None = None
        self._ard: bool | None = None

    def min_points(self, d: int) -> int:
        return d + 1

    # kernel ----------------------------------------------------------------
    @staticmethod
    def _scaled_sq(X1, X2, ell):
        diff = (X1[:, None, :] - X2[None, :, :]) / ell
        return diff ** 2  # (n1, n2, d)

    def _split(self, theta, d):
        k = d if self._ard else 1
        ell = np.exp(theta[:k]) * np.ones(d)
        return ell, np.exp(theta[k]), np.exp(theta[k + 1])

    def _neg_log_post(self, theta, X, y):
        n, d = X.shape
        ell, sf2, sn2 = self._split(theta, d)
        D2 = self._scaled_sq(X, X, ell)
        r2 = D2.sum(-1)
        r = np.sqrt(np.maximum(r2, 0.0))
        e = np.exp(-_SQ5 * r)
        Kf = sf2 * (1.0 + _SQ5 * r + 5.0 / 3.0 * r2) * e
        Ky = Kf + (sn2 + 1e-10) * np.eye(n)
        try:
            c = cho_factor(Ky, lower=True)
        except np.linalg.LinAlgError:
            return 1e25, np.zeros_like(theta)
        alpha = cho_solve(c, y)
        logdet = 2.0 * np.sum(np.log(np.diag(c[0])))
        nll = 0.5 * y @ alpha + 0.5 * logdet + 0.5 * n * _LOG2PI
        k = d if self._ard else 1
        mu_l = np.log(0.4 * np.sqrt(d))
        nll += 0.5 * np.sum((theta[:k] - mu_l) ** 2) + 0.5 * theta[k] ** 2 \
            + (theta[k + 1] - np.log(1e-3)) ** 2 / 18.0
        W = np.outer(alpha, alpha) - cho_solve(c, np.eye(n))
        common = sf2 * 5.0 / 3.0 * (1.0 + _SQ5 * r) * e
        grad = np.empty_like(theta)
        if self._ard:
            for j in range(d):
                grad[j] = -0.5 * np.sum(W * (common * D2[:, :, j]))
        else:
            grad[0] = -0.5 * np.sum(W * (common * r2))
        grad[k] = -0.5 * np.sum(W * Kf)
        grad[k + 1] = -0.5 * sn2 * np.trace(W)
        grad[:k] += theta[:k] - mu_l
        grad[k] += theta[k]
        grad[k + 1] += (theta[k + 1] - np.log(1e-3)) / 9.0
        return nll, grad

    def fit(self, X, y, optimize=True):
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        n, d = X.shape
        if n < self.min_points(d):
            return False
        ard = n >= 2 * d
        if self._theta is None or ard != self._ard:
            optimize = True
            self._theta = None
        self._ard = ard
        k = d if ard else 1
        if optimize:
            Xo, yo = X, y
            if n > self.max_opt_points:  # most recent points plus an even spread
                m = self.max_opt_points // 2
                rest = np.linspace(0, n - m - 1, self.max_opt_points - m).astype(int)
                idx = np.unique(np.r_[rest, np.arange(n - m, n)])
                Xo, yo = X[idx], y[idx]
            mu_l = np.log(0.4 * np.sqrt(d))
            prior = np.r_[np.full(k, mu_l), 0.0, np.log(1e-3)]
            starts = [prior, np.r_[np.full(k, mu_l - 1.2), 0.0, np.log(1e-3)]]
            if self._theta is not None:
                starts.insert(0, self._theta)
            bounds = [(np.log(1e-3), np.log(1e2))] * k + [(-10, 10), (np.log(1e-8), 0.0)]
            best = None
            for t0 in starts[: max(1, self.n_restarts)]:
                try:
                    res = minimize(self._neg_log_post, t0, args=(Xo, yo), jac=True,
                                   method="L-BFGS-B", bounds=bounds,
                                   options={"maxiter": 200})
                except (ValueError, FloatingPointError):
                    continue
                if np.isfinite(res.fun) and (best is None or res.fun < best.fun):
                    best = res
            if best is None:
                return False
            self._theta = best.x
        return self._finalize(X, y)

    def _finalize(self, X, y):
        n, d = X.shape
        ell, sf2, sn2 = self._split(self._theta, d)
        self._X, self._ell, self._sf2, self._sn2 = X, ell, sf2, sn2
        K = self._k(X, X) + (sn2 + 1e-10) * np.eye(n)
        try:
            self._L = np.linalg.cholesky(K)
        except np.linalg.LinAlgError:
            return False
        self._alpha = cho_solve((self._L, True), y)
        Kinv_diag = np.diag(cho_solve((self._L, True), np.eye(n)))
        self._loo_mu = y - self._alpha / Kinv_diag
        self._loo_sd = np.sqrt(1.0 / Kinv_diag)
        return bool(np.all(np.isfinite(self._loo_mu)))

    def _k(self, X1, X2):
        r2 = self._scaled_sq(X1, X2, self._ell).sum(-1)
        r = np.sqrt(np.maximum(r2, 0.0))
        return self._sf2 * (1.0 + _SQ5 * r + 5.0 / 3.0 * r2) * np.exp(-_SQ5 * r)

    def predict(self, X):
        X = np.atleast_2d(np.asarray(X, float))
        Ks = self._k(X, self._X)
        mu = Ks @ self._alpha
        v = solve_triangular(self._L, Ks.T, lower=True)
        var = self._sf2 - np.sum(v ** 2, axis=0) + self._sn2
        return mu, np.sqrt(np.maximum(var, 1e-12))

    def loo(self):
        return self._loo_mu, self._loo_sd


# ------------------------------------------------------------- Bayesian poly
def _poly_features(Z: np.ndarray, kind: str) -> np.ndarray:
    n, d = Z.shape
    cols = [np.ones((n, 1)), Z]
    if kind in ("diag", "full"):
        cols.append(Z ** 2)
    if kind == "full":
        iu = np.triu_indices(d, k=1)
        cols.append(Z[:, iu[0]] * Z[:, iu[1]])
    return np.hstack(cols)


def _n_features(d: int, kind: str) -> int:
    return {"linear": 1 + d, "diag": 1 + 2 * d,
            "full": 1 + 2 * d + d * (d - 1) // 2}[kind]


class BayesianPolynomial(Member):
    """Bayesian linear regression on polynomial features of z = 2x - 1.

    The prior precision alpha and noise precision beta maximize the evidence
    (MacKay's fixed point); the feature set with the highest evidence among
    linear, diagonal quadratic and full quadratic (if at most `max_full`
    terms) is kept.
    """

    name = "bpoly"

    def __init__(self, max_full: int = 150, max_iter: int = 300):
        self.max_full = max_full
        self.max_iter = max_iter

    def min_points(self, d: int) -> int:
        return 2

    def _fit_kind(self, Phi, y):
        n, p = Phi.shape
        lam0, V = np.linalg.eigh(Phi.T @ Phi)
        lam0 = np.maximum(lam0, 0.0)
        Pty = V.T @ (Phi.T @ y)
        alpha, beta = 1.0, 1.0 / max(np.var(y), 1e-6)
        for _ in range(self.max_iter):
            lam = beta * lam0
            m_eig = beta * Pty / (alpha + lam)
            m = V @ m_eig
            gamma = np.sum(lam / (alpha + lam))
            res = y - Phi @ m
            a_new = gamma / max(m @ m, 1e-12)
            b_new = max(n - gamma, 1e-6) / max(res @ res, 1e-12)
            a_new = float(np.clip(a_new, 1e-10, 1e10))
            b_new = float(np.clip(b_new, 1e-10, 1e10))
            done = abs(a_new - alpha) <= 1e-8 * alpha and abs(b_new - beta) <= 1e-8 * beta
            alpha, beta = a_new, b_new
            if done:
                break
        lam = beta * lam0
        m = V @ (beta * Pty / (alpha + lam))
        res = y - Phi @ m
        logev = 0.5 * p * np.log(alpha) + 0.5 * n * np.log(beta) \
            - 0.5 * beta * res @ res - 0.5 * alpha * m @ m \
            - 0.5 * np.sum(np.log(alpha + lam)) - 0.5 * n * _LOG2PI
        S = (V / (alpha + lam)) @ V.T
        return logev, alpha, beta, m, S

    def fit(self, X, y, optimize=True):
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        n, d = X.shape
        if n < self.min_points(d):
            return False
        Z = 2.0 * X - 1.0
        best = None
        for kind in ("linear", "diag", "full"):
            if kind == "full" and _n_features(d, kind) > self.max_full:
                continue
            Phi = _poly_features(Z, kind)
            out = self._fit_kind(Phi, y)
            if np.isfinite(out[0]) and (best is None or out[0] > best[0][0]):
                best = (out, kind, Phi)
        if best is None:
            return False
        (self.log_evidence, self._a, self._b, self._m, self._S), self.kind, Phi = best
        s = np.einsum("ij,jk,ik->i", Phi, self._S, Phi)
        h = np.minimum(self._b * s, 1.0 - 1e-9)
        e = y - Phi @ self._m
        self._loo_mu = y - e / (1.0 - h)
        self._loo_sd = np.sqrt(1.0 / self._b + s / (1.0 - h))
        return True

    def predict(self, X):
        Phi = _poly_features(2.0 * np.atleast_2d(np.asarray(X, float)) - 1.0, self.kind)
        mu = Phi @ self._m
        var = 1.0 / self._b + np.einsum("ij,jk,ik->i", Phi, self._S, Phi)
        return mu, np.sqrt(var)

    def loo(self):
        return self._loo_mu, self._loo_sd


# ------------------------------------------------------------ thin-plate spline
def _tps_phi(r: np.ndarray) -> np.ndarray:
    with np.errstate(divide="ignore", invalid="ignore"):
        out = r ** 2 * np.log(r)
    return np.where(r > 0.0, out, 0.0)


class ThinPlateSpline(Member):
    """Thin-plate spline interpolant with a linear polynomial tail.

    Uncertainty: log sigma(x) = a + b log(1 + dist(x)/h), b in [0, 5], with
    dist the distance to the nearest training point and h the median
    nearest-neighbour distance; (a, b) minimize the Gaussian NLL of the exact
    LOO residuals.
    """

    name = "tps"

    def __init__(self, nugget: float = 1e-10):
        self.nugget = nugget

    def min_points(self, d: int) -> int:
        return d + 2

    def fit(self, X, y, optimize=True):
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        n, d = X.shape
        if n < self.min_points(d):
            return False
        R = cdist(X, X)
        Phi = _tps_phi(R) + self.nugget * np.eye(n)
        P = np.hstack([np.ones((n, 1)), X])
        A = np.zeros((n + d + 1, n + d + 1))
        A[:n, :n], A[:n, n:], A[n:, :n] = Phi, P, P.T
        try:
            Ainv = np.linalg.inv(A)
        except np.linalg.LinAlgError:
            return False
        sol = Ainv @ np.r_[y, np.zeros(d + 1)]
        if not np.all(np.isfinite(sol)):
            return False
        self._X, self._c, self._poly = X, sol[:n], sol[n:]
        diag = np.diag(Ainv)[:n]
        if np.any(np.abs(diag) < 1e-300):
            return False
        e = self._c / diag  # Rippa: exact LOO residual y_i - s_{-i}(x_i)
        Rn = R + np.diag(np.full(n, np.inf))
        nn = Rn.min(axis=1)
        self._h = float(np.median(nn)) if np.median(nn) > 0 else 1.0
        g = np.log1p(nn / self._h)
        e2 = np.maximum(e ** 2, 1e-12)

        def nll_b(b):
            a = 0.5 * np.log(np.mean(e2 * np.exp(-2.0 * b * g)))
            return np.sum(a + b * g) + 0.5 * n, a

        res = minimize_scalar(lambda b: nll_b(b)[0], bounds=(0.0, 5.0), method="bounded")
        self._b = float(res.x)
        self._a = float(nll_b(self._b)[1])
        self._loo_mu = y - e
        self._loo_sd = np.exp(self._a + self._b * g)
        return True

    def predict(self, X):
        X = np.atleast_2d(np.asarray(X, float))
        R = cdist(X, self._X)
        mu = _tps_phi(R) @ self._c + self._poly[0] + X @ self._poly[1:]
        dist = R.min(axis=1)
        sd = np.exp(self._a + self._b * np.log1p(dist / self._h))
        return mu, sd

    def loo(self):
        return self._loo_mu, self._loo_sd


# ------------------------------------------------------------------ NN ensemble
class NNEnsemble(Member):
    """Optional deep ensemble with Gaussian-NLL heads (requires PyTorch).

    Held-out predictives come from K-fold cross-validation, since no exact LOO
    formula exists for neural networks.
    """

    name = "nn"

    def __init__(self, n_members: int = 5, hidden: int = 64, epochs: int = 400,
                 lr: float = 3e-3, weight_decay: float = 1e-4, folds: int = 5,
                 seed: int = 0):
        self.n_members, self.hidden, self.epochs = n_members, hidden, epochs
        self.lr, self.weight_decay, self.folds, self.seed = lr, weight_decay, folds, seed

    def min_points(self, d: int) -> int:
        return max(10, 2 * self.folds)

    def _train(self, X, y, seed):
        import torch
        from torch import nn
        torch.manual_seed(seed)
        rng = np.random.default_rng(seed)
        d = X.shape[1]
        nets = []
        for k in range(self.n_members):
            net = nn.Sequential(nn.Linear(d, self.hidden), nn.SiLU(),
                                nn.Linear(self.hidden, self.hidden), nn.SiLU(),
                                nn.Linear(self.hidden, 2))
            idx = rng.integers(0, len(y), len(y))  # bootstrap resample
            xt = torch.tensor(X[idx], dtype=torch.float32)
            yt = torch.tensor(y[idx], dtype=torch.float32)
            opt = torch.optim.Adam(net.parameters(), lr=self.lr,
                                   weight_decay=self.weight_decay)
            for _ in range(self.epochs):
                opt.zero_grad()
                out = net(xt)
                var = torch.nn.functional.softplus(out[:, 1]) + 1e-6
                loss = torch.mean(0.5 * (yt - out[:, 0]) ** 2 / var + 0.5 * torch.log(var))
                loss.backward()
                opt.step()
            nets.append(net)
        return nets

    @staticmethod
    def _predict_nets(nets, X):
        import torch
        xt = torch.tensor(np.atleast_2d(X), dtype=torch.float32)
        with torch.no_grad():
            outs = [net(xt).numpy() for net in nets]
        mus = np.array([o[:, 0] for o in outs])
        vars_ = np.array([np.log1p(np.exp(o[:, 1])) + 1e-6 for o in outs])
        mu = mus.mean(0)
        var = vars_.mean(0) + mus.var(0, ddof=1 if len(nets) > 1 else 0)
        return mu, np.sqrt(var)

    def fit(self, X, y, optimize=True):
        try:
            import torch  # noqa: F401
        except ImportError:
            return False
        X = np.asarray(X, float)
        y = np.asarray(y, float)
        n, d = X.shape
        if n < self.min_points(d):
            return False
        self._nets = self._train(X, y, self.seed)
        mu_cv, sd_cv = np.empty(n), np.empty(n)
        folds = np.array_split(np.random.default_rng(self.seed).permutation(n), self.folds)
        for f, test in enumerate(folds):
            train = np.setdiff1d(np.arange(n), test)
            nets = self._train(X[train], y[train], self.seed + 1 + f)
            mu_cv[test], sd_cv[test] = self._predict_nets(nets, X[test])
        self._loo_mu, self._loo_sd = mu_cv, sd_cv
        return True

    def predict(self, X):
        return self._predict_nets(self._nets, X)

    def loo(self):
        return self._loo_mu, self._loo_sd


def make_member(name: str) -> Member:
    """Create a member from its short name: 'gp', 'bpoly', 'tps' or 'nn'."""
    table = {"gp": GaussianProcess, "bpoly": BayesianPolynomial,
             "tps": ThinPlateSpline, "nn": NNEnsemble}
    if name not in table:
        raise KeyError(f"Unknown member '{name}'; choose from {sorted(table)}")
    return table[name]()


def members_list(names: list[str]) -> list[Member]:
    return [make_member(n) for n in names]
