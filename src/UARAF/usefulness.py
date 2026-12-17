# SPDX-License-Identifier: GPL-3.0-or-later
# Uncertainty-Aware Relative Adequacy Framework (UARAF)
# Copyright (C) Ahmed H. Bayoumy
"""Would a predicted response vector improve the search?

Single objective: a sample is useful if it would be a full or partial
success of MADS with the progressive barrier (Audet & Dennis 2009).

Multiple objectives: a feasible sample is useful if it dominates a point of
the current non-dominated list, extends it (beats the best value of some
objective), or is non-dominated and reduces the largest normalized gap of the
list as measured by the DMulti-MADS diversity indicator gamma (Bigeon, Le
Digabel & Salomon 2021). Infeasible samples follow the progressive-barrier
rule.

All functions are vectorized over samples.
"""
from __future__ import annotations

from dataclasses import dataclass, field

import numpy as np

__all__ = [
    "MOReference",
    "SOReference",
    "gamma_indicator",
    "largest_gap",
    "squared_violation",
    "useful_mo",
    "useful_so",
]


def squared_violation(G: np.ndarray) -> np.ndarray:
    """h(g) = sum_j max(0, g_j)^2 over the last axis (0 if no constraint)."""
    G = np.asarray(G, float)
    if G.size == 0 or G.shape[-1] == 0:
        return np.zeros(G.shape[:-1])
    return np.sum(np.maximum(G, 0.0) ** 2, axis=-1)


@dataclass
class SOReference:
    """HF-verified references of a single-objective search (frozen per iteration).

    Attributes:
        f_feasible: best feasible objective (inf if none).
        f_infeasible, h_infeasible: infeasible incumbent (inf if none).
        h_max: barrier threshold.
    """

    f_feasible: float = np.inf
    f_infeasible: float = np.inf
    h_infeasible: float = np.inf
    h_max: float = np.inf


@dataclass
class MOReference:
    """HF-verified references of a multi-objective search.

    Attributes:
        front: objective vectors of the feasible non-dominated list, (L, p).
        f_infeasible, h_infeasible: infeasible incumbent (objective vector, violation).
        h_max: barrier threshold.
    """

    front: np.ndarray = field(default_factory=lambda: np.zeros((0, 2)))
    f_infeasible: np.ndarray | None = None
    h_infeasible: float = np.inf
    h_max: float = np.inf


def _infeasible_useful(h, f_dominates_or_better, ref_h, h_max):
    # a non-finite violation (e.g. a violated extreme-barrier constraint) is never useful
    return np.isfinite(h) & (h > 0) & (h <= h_max) & (
        (h < ref_h) | ((h <= ref_h) & f_dominates_or_better))


def useful_so(f: np.ndarray, h: np.ndarray, ref: SOReference, tol: float = 0.0) -> np.ndarray:
    """Usefulness of samples with objective f (N,) and violation h (N,)."""
    f = np.asarray(f, float)
    h = np.asarray(h, float)
    feas = (h <= 0) & (f < ref.f_feasible - tol)
    infeas = _infeasible_useful(h, f < ref.f_infeasible - tol, ref.h_infeasible, ref.h_max)
    return feas | infeas


def gamma_indicator(F: np.ndarray) -> np.ndarray:
    """DMulti-MADS gamma_i(x^j) for a list F (L, p); returns (L, p).

    For each objective the list is sorted; interior points get the normalized
    distance between their two neighbours, extreme points twice the distance
    to their only neighbour. A zero span is replaced by 1, as in OMADS.
    """
    F = np.asarray(F, float)
    L, p = F.shape
    G = np.zeros((L, p))
    if L < 2:
        return G
    for i in range(p):
        order = np.argsort(F[:, i], kind="stable")
        v = F[order, i]
        span = v[-1] - v[0]
        span = span if span > 0 else 1.0
        g = np.empty(L)
        g[0] = 2.0 * (v[1] - v[0]) / span
        g[-1] = 2.0 * (v[-1] - v[-2]) / span
        if L > 2:
            g[1:-1] = (v[2:] - v[:-2]) / span
        G[order, i] = g
    return G


def largest_gap(F: np.ndarray) -> float:
    """Gamma(L) = max_j max_i gamma_i(x^j)."""
    F = np.asarray(F, float)
    return float(gamma_indicator(F).max()) if F.shape[0] >= 2 else np.inf


def _largest_gap_with(front: np.ndarray, Y: np.ndarray) -> np.ndarray:
    """Gamma(front U {y}) for every row y of Y, vectorized. Returns (N,)."""
    L, p = front.shape
    N = Y.shape[0]
    out = np.zeros(N)
    for i in range(p):
        V = np.sort(np.concatenate([np.broadcast_to(front[:, i], (N, L)), Y[:, i:i + 1]], axis=1), axis=1)
        span = V[:, -1] - V[:, 0]
        span = np.where(span > 0, span, 1.0)
        g_first = 2.0 * (V[:, 1] - V[:, 0]) / span
        g_last = 2.0 * (V[:, -1] - V[:, -2]) / span
        g_int = ((V[:, 2:] - V[:, :-2]) / span[:, None]).max(axis=1) if L + 1 > 2 else np.zeros(N)
        out = np.maximum(out, np.maximum(np.maximum(g_first, g_last), g_int))
    return out


def useful_mo(F: np.ndarray, h: np.ndarray, ref: MOReference, tol: float = 1e-12) -> np.ndarray:
    """Usefulness of samples with objectives F (N, p) and violation h (N,)."""
    F = np.atleast_2d(np.asarray(F, float))
    h = np.asarray(h, float)
    N, p = F.shape
    front = np.asarray(ref.front, float).reshape(-1, p)
    feasible = h <= 0
    useful = np.zeros(N, bool)
    if front.shape[0] == 0:
        useful |= feasible
    else:
        le = np.all(F[:, None, :] <= front[None, :, :], axis=2)
        lt = np.any(F[:, None, :] < front[None, :, :], axis=2)
        dominates = np.any(le & lt, axis=1)
        dominated = np.any(np.all(front[None, :, :] <= F[:, None, :], axis=2)
                           & np.any(front[None, :, :] < F[:, None, :], axis=2), axis=1)
        equal = np.any(np.all(front[None, :, :] == F[:, None, :], axis=2), axis=1)
        extends = np.any(F < front.min(axis=0)[None, :], axis=1)
        indifferent = ~dominates & ~dominated & ~equal
        if front.shape[0] <= 2:
            diversity = indifferent
        else:
            diversity = np.zeros(N, bool)
            cand = feasible & indifferent & ~extends
            if np.any(cand):
                diversity[cand] = _largest_gap_with(front, F[cand]) < largest_gap(front) - tol
        useful |= feasible & (dominates | extends | diversity)
    if ref.f_infeasible is not None and np.isfinite(ref.h_infeasible):
        fi = np.asarray(ref.f_infeasible, float).reshape(1, p)
        better = np.all(F <= fi, axis=1) & np.any(F < fi, axis=1)
    else:
        better = np.ones(N, bool)
    useful |= _infeasible_useful(h, better, ref.h_infeasible, ref.h_max)
    return useful
