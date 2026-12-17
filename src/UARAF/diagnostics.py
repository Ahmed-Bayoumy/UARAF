# SPDX-License-Identifier: GPL-3.0-or-later
# Uncertainty-Aware Relative Adequacy Framework (UARAF)
# Copyright (C) Ahmed H. Bayoumy
"""Scores of probabilistic predictions (Gneiting & Raftery 2007).

Used to compare inadequacy models (e.g. the default mixture against the
neural-network ensemble) on held-out reference data.
"""
from __future__ import annotations

import numpy as np
from scipy.special import ndtr

__all__ = ["coverage", "gaussian_crps", "gaussian_nll", "pit", "score_predictions"]


def gaussian_nll(y, mu, sigma) -> float:
    """Mean negative log likelihood of y under N(mu, sigma^2)."""
    y, mu, sigma = (np.asarray(a, float) for a in (y, mu, sigma))
    s = np.maximum(sigma, 1e-300)
    return float(np.mean(0.5 * ((y - mu) / s) ** 2 + np.log(s) + 0.5 * np.log(2 * np.pi)))


def gaussian_crps(y, mu, sigma) -> float:
    """Mean continuous ranked probability score of N(mu, sigma^2)."""
    y, mu, sigma = (np.asarray(a, float) for a in (y, mu, sigma))
    s = np.maximum(sigma, 1e-300)
    z = (y - mu) / s
    pdf = np.exp(-0.5 * z * z) / np.sqrt(2 * np.pi)
    return float(np.mean(s * (z * (2 * ndtr(z) - 1) + 2 * pdf - 1 / np.sqrt(np.pi))))


def coverage(y, mu, sigma, k: float = 2.0) -> float:
    """Fraction of y within mu +- k sigma."""
    y, mu, sigma = (np.asarray(a, float) for a in (y, mu, sigma))
    return float(np.mean(np.abs(y - mu) <= k * sigma))


def pit(y, mu, sigma) -> np.ndarray:
    """Probability integral transform values (uniform if calibrated)."""
    y, mu, sigma = (np.asarray(a, float) for a in (y, mu, sigma))
    return ndtr((y - mu) / np.maximum(sigma, 1e-300))


def score_predictions(y, mu, sigma) -> dict[str, float]:
    """RMSE, NLL, CRPS and 1/2-sigma coverage in one dictionary."""
    y, mu = np.asarray(y, float), np.asarray(mu, float)
    return {"rmse": float(np.sqrt(np.mean((y - mu) ** 2))),
            "nll": gaussian_nll(y, mu, sigma), "crps": gaussian_crps(y, mu, sigma),
            "cov1": coverage(y, mu, sigma, 1.0), "cov2": coverage(y, mu, sigma, 2.0)}
