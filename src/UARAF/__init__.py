# SPDX-License-Identifier: GPL-3.0-or-later
# ruff: noqa: N999
# Uncertainty-Aware Relative Adequacy Framework (UARAF)
# Copyright (C) Ahmed H. Bayoumy
"""UARAF: uncertainty-aware multimodel management for design optimization.

Sources (e.g. MDA variants of different adequacy) are linked by a graph of
learned relative inadequacies. A candidate is evaluated by the most adequate
source for its cost, its responses are rectified toward the reference source,
and the probability that it improves the search decides whether the
reference must be evaluated. See docs/theory.md.
"""
from .agreement import agreement, kendall_lower_bound, kendall_tau
from .data import MultisourceDataset, Source
from .diagnostics import score_predictions
from .manager import UARAF, Decision, Selection, UARAFOptions
from .members import BayesianPolynomial, GaussianProcess, NNEnsemble, ThinPlateSpline
from .mixture import EdgeModel, InadequacyMixture
from .usefulness import (
                         MOReference,
                         SOReference,
                         gamma_indicator,
                         largest_gap,
                         squared_violation,
                         useful_mo,
                         useful_so,
)

__version__ = "2612.0"

__all__ = [
                         "UARAF",
                         "BayesianPolynomial",
                         "Decision",
                         "EdgeModel",
                         "GaussianProcess",
                         "InadequacyMixture",
                         "MOReference",
                         "MultisourceDataset",
                         "NNEnsemble",
                         "SOReference",
                         "Selection",
                         "Source",
                         "ThinPlateSpline",
                         "UARAFOptions",
                         "agreement",
                         "gamma_indicator",
                         "kendall_lower_bound",
                         "kendall_tau",
                         "largest_gap",
                         "score_predictions",
                         "squared_violation",
                         "useful_mo",
                         "useful_so",
]
