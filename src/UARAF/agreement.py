# SPDX-License-Identifier: GPL-3.0-or-later
# Uncertainty-Aware Relative Adequacy Framework (UARAF)
# Copyright (C) Ahmed H. Bayoumy
"""Rank agreement between two sources (Kendall's tau, conservative).

For continuous responses without ties, (1 + tau) / 2 is the probability that
two sources rank a random pair of designs the same way. The agreement uses a
one-sided lower confidence bound of tau based on the variance bound
Var(tau_hat) <= 2 (1 - tau^2) / n (Kendall & Gibbons, Rank Correlation
Methods, 1990).
"""
from __future__ import annotations

import numpy as np
from scipy.special import ndtri
from scipy.stats import kendalltau

__all__ = ["agreement", "kendall_lower_bound", "kendall_tau"]


def kendall_tau(ya: np.ndarray, yb: np.ndarray) -> float:
    """Sample Kendall tau-b; 1 for identical responses, 0 when undefined."""
    ya = np.asarray(ya, float)
    yb = np.asarray(yb, float)
    if ya.size < 2:
        return 0.0
    if np.array_equal(ya, yb):
        return 1.0
    tau = kendalltau(ya, yb).statistic
    return float(tau) if np.isfinite(tau) else 0.0


def kendall_lower_bound(ya: np.ndarray, yb: np.ndarray, alpha: float = 0.05) -> float:
    """One-sided (1 - alpha) lower confidence bound of Kendall's tau."""
    n = np.asarray(ya).size
    tau = kendall_tau(ya, yb)
    if n < 2:
        return -1.0
    if tau >= 1.0:
        return 1.0
    half = ndtri(1.0 - alpha) * np.sqrt(2.0 * (1.0 - tau ** 2) / n)
    return float(np.clip(tau - half, -1.0, 1.0))


def agreement(tau_low: float, floor: float = 0.4) -> float:
    """Edge agreement a = max((1 + tau_low) / 2, floor) in [floor, 1]."""
    return float(max(0.5 * (1.0 + tau_low), floor))
