# SPDX-License-Identifier: GPL-3.0-or-later
# Uncertainty-Aware Relative Adequacy Framework (UARAF)
# Copyright (C) Ahmed H. Bayoumy
"""UARAF manager: adequacy graph, source selection, rectification and the
decision on whether a candidate needs a reference evaluation.

Typical use inside a direct-search loop (see docs/theory.md, Algorithm 1)::

    uaraf = UARAF(dataset, objectives=["f"], constraints=["g1"], lower=lb, upper=ub)
    uaraf.fit()
    sel = uaraf.select(x)                           # before any evaluation
    if sel.source == uaraf.reference:
        y = run(sel.source, x)                      # reference evaluation
    else:
        y_s = run(sel.source, x)
        dec = uaraf.assess(x, sel.source, y_s, references, selection=sel)
        if dec.verdict == "reject":
            uaraf.record_prediction(dec)            # rectified, unsuccessful
        else:
            y = run(uaraf.reference, x)             # verify with the reference
            uaraf.register_outcome(dec, y, references)
    uaraf.update(x, source, y)                      # add data; uaraf.maybe_refit()
"""
from __future__ import annotations

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from itertools import combinations, pairwise

import numpy as np
from scipy.stats import qmc

from .agreement import agreement, kendall_lower_bound
from .data import MultisourceDataset
from .mixture import EdgeModel
from .usefulness import (
    MOReference,
    SOReference,
    squared_violation,
    useful_mo,
    useful_so,
)

__all__ = ["UARAF", "Decision", "Selection", "UARAFOptions"]

Path = tuple[str, ...]
Reference = SOReference | MOReference


@dataclass
class UARAFOptions:
    """Options of the framework (defaults: docs/theory.md, Sec. 9)."""

    members: tuple[str, ...] = ("gp", "tps", "bpoly")
    weight_floor: float = 0.02
    scale_clip: tuple[float, float] = (0.3, 10.0)
    sigma_floor_rel: float = 1e-3
    tau_confidence: float = 0.05
    agreement_floor: float = 0.4
    relevance: float = 1.0       # alpha: exponent of agreement
    confidence: float = 1.0      # beta: exponent of the uncertainty factor
    acceleration: float = 0.5    # gamma: exponent of the cost ratio
    max_hops: int = 3
    n_min_edge: int = 3
    n_samples: int = 2048
    u_min: float = 0.05
    extrapolation_factor: float = 3.0
    min_members: int = 2
    contested_weight: float = 0.15
    mesh_guard: bool = False
    mesh_accuracy: float = 0.1
    mesh_rate: float = 1.0
    companion_cost_ratio: float = 0.2
    retrain_every: int = 10
    closure_tol: float = 3.0
    variance_rule: str = "independent"
    decision: str = "probabilistic"   # 'mean': ablation that ignores the uncertainty
    seed: int = 0

    def __post_init__(self):
        if not self.members:
            raise ValueError("members must not be empty")
        for name, val in (("relevance", self.relevance), ("confidence", self.confidence),
                          ("acceleration", self.acceleration)):
            if val < 0:
                raise ValueError(f"{name} must be >= 0")
        if not 0.0 < self.u_min < 1.0:
            raise ValueError("u_min must be in (0, 1)")
        if not 0.0 < self.tau_confidence < 0.5:
            raise ValueError("tau_confidence must be in (0, 0.5)")
        if not 0.0 <= self.agreement_floor <= 1.0:
            raise ValueError("agreement_floor must be in [0, 1]")
        if self.max_hops < 1 or self.n_min_edge < 2 or self.n_samples < 16:
            raise ValueError("max_hops >= 1, n_min_edge >= 2 and n_samples >= 16 required")
        if self.decision not in ("probabilistic", "mean"):
            raise ValueError("decision must be 'probabilistic' or 'mean'")
        if self.variance_rule not in ("independent", "conservative"):
            raise ValueError("variance_rule must be 'independent' or 'conservative'")


@dataclass
class Selection:
    """Result of source selection at one point (made before any evaluation)."""

    source: str
    score: float
    paths: dict[str, Path]
    path_sigma: dict[str, float]
    scores: dict[str, float]


@dataclass
class Decision:
    """Assessment of a candidate evaluated by a non-reference source."""

    x: np.ndarray
    source: str
    paths: dict[str, Path]
    y_source: dict[str, float]
    y_hat: dict[str, float]
    sigma: dict[str, float]
    u: float
    guards: list[str]
    verdict: str                      # 'reference' | 'reject' | 'verify'
    samples: dict[str, np.ndarray] | None = field(default=None, repr=False)

    @property
    def p_no_improvement(self) -> float:
        return 1.0 - self.u


class UARAF:
    """Uncertainty-aware relative adequacy framework.

    Args:
        dataset: paired multisource data (sources = e.g. MDA variants).
        objectives: names of the objective outputs (1 for SO, >1 for MO).
        constraints: names of constraint outputs (g <= 0 is feasible).
        lower, upper: variable bounds used to scale inputs to the unit cube;
            inferred from the data at the first fit when omitted.
        options: UARAFOptions.
        violation: maps constraint samples (N, n_g) to violations (N,).
    """

    def __init__(self, dataset: MultisourceDataset, objectives: Sequence[str],
                 constraints: Sequence[str] = (), lower=None, upper=None,
                 options: UARAFOptions | None = None,
                 violation: Callable[[np.ndarray], np.ndarray] = squared_violation):
        self.data = dataset
        self.objectives = list(objectives)
        self.constraints = list(constraints)
        if not self.objectives:
            raise ValueError("At least one objective is required")
        missing = [q for q in self.outputs if q not in dataset.output_names]
        if missing:
            raise KeyError(f"Outputs not in the dataset: {missing}")
        self.opt = options or UARAFOptions()
        self.violation = violation
        self.lower = None if lower is None else np.asarray(lower, float)
        self.upper = None if upper is None else np.asarray(upper, float)
        self.edges: dict[tuple[str, str], EdgeModel] = {}
        self.agreements: dict[tuple[str, str], dict[str, float]] = {}
        self.sigma_ref: dict[str, float] = {}
        self.epoch = 0
        self.decisions: list[Decision] = []
        self.outcomes: list[dict] = []
        self._fit_counts: dict[tuple[str, str], int] = {}
        self._adj: dict[str, list[str]] = {}
        self._path_cache: dict[str, list[Path]] = {}
        self._crn: dict[tuple[str, str], np.ndarray] = {}

    # ------------------------------------------------------------- properties
    @property
    def outputs(self) -> list[str]:
        return self.objectives + self.constraints

    @property
    def reference(self) -> str:
        return self.data.reference

    @property
    def is_fitted(self) -> bool:
        return self.epoch > 0

    def companions(self) -> list[str]:
        """Cheap sources to evaluate alongside the reference (paired data)."""
        c_ref = self.data.cost(self.reference)
        return [s for s in self.data.source_names if s != self.reference
                and self.data.cost(s) <= self.opt.companion_cost_ratio * c_ref]

    # ------------------------------------------------------------------ helpers
    def _vec(self, x) -> np.ndarray:
        return self.data._as_vector(x)

    def _unit(self, X) -> np.ndarray:
        X = np.atleast_2d(np.asarray(X, float))
        return (X - self.lower) / (self.upper - self.lower)

    def _orient(self, u: str, v: str) -> tuple[tuple[str, str], float]:
        """Canonical edge of the step u -> v and the sign of delta_uv."""
        if (u, v) in self.edges:
            return (u, v), 1.0
        return (v, u), -1.0

    # --------------------------------------------------------------------- fit
    def fit(self) -> UARAF:
        """(Re)fit every edge with enough paired data, the agreements, the
        output scales and the common random numbers."""
        d = self.data
        if self.lower is None or self.upper is None:
            allX = np.array(d._x)
            lo, hi = allX.min(axis=0), allX.max(axis=0)
            pad = np.where(hi > lo, 0.0, 1.0)
            self.lower = lo - pad if self.lower is None else self.lower
            self.upper = hi + pad if self.upper is None else self.upper
        if np.any(self.upper <= self.lower):
            raise ValueError("upper must exceed lower for every variable")
        for q in self.outputs:
            _, yh = d.evaluated(self.reference, q)
            s = 1.4826 * np.median(np.abs(yh - np.median(yh))) if yh.size else 0.0
            if not s > 0:
                s = float(np.std(yh)) if yh.size > 1 else 0.0
            self.sigma_ref[q] = s if s > 0 else 1.0
        floors = {q: self.opt.sigma_floor_rel * self.sigma_ref[q] for q in self.outputs}
        new_edges: dict[tuple[str, str], EdgeModel] = {}
        for a, b in d.edges(self.opt.n_min_edge):
            ids = d.paired_ids(a, b, self.outputs)
            if len(ids) < self.opt.n_min_edge:
                continue
            X = self._unit(np.array([d._x[i] for i in ids]))
            model = self.edges.get((a, b)) or EdgeModel(
                a, b, self.outputs, self.opt.members, self.opt.weight_floor,
                self.opt.scale_clip, floors)
            for q in self.outputs:
                model.mixtures[q].sigma_floor = floors[q]
            payload, agr = {}, {}
            for q in self.outputs:
                ya = np.array([d.value(i, a, q) for i in ids])
                yb = np.array([d.value(i, b, q) for i in ids])
                payload[q] = (X, ya - yb)
                agr[q] = agreement(kendall_lower_bound(ya, yb, self.opt.tau_confidence),
                                   self.opt.agreement_floor)
            model.fit(payload)
            new_edges[(a, b)] = model
            self.agreements[(a, b)] = agr
            self._fit_counts[(a, b)] = len(ids)
        self.edges = new_edges
        self._adj = {s: [] for s in d.source_names}
        for a, b in self.edges:
            self._adj[a].append(b)
            self._adj[b].append(a)
        self._path_cache = {}
        self.epoch += 1
        self._draw_crn()
        return self

    def _draw_crn(self):
        """Common random numbers: one Sobol column per (edge, output),
        copula-correlated within each edge; regenerated every epoch."""
        cols = [(e, q) for e in self.edges for q in self.outputs]
        self._crn = {}
        if not cols:
            return
        sob = qmc.Sobol(d=len(cols), scramble=True, seed=self.opt.seed + 7919 * self.epoch)
        N = self.opt.n_samples
        m = int(np.log2(N))
        U = sob.random_base2(m) if 2 ** m == N else sob.random(N)
        k = 0
        for e, model in self.edges.items():
            R = len(self.outputs)
            Ue = model.correlate(U[:, k:k + R])
            for j, q in enumerate(self.outputs):
                self._crn[(e, q)] = Ue[:, j]
            k += R

    def needs_refit(self, new_incumbent: bool = False) -> bool:
        """True when an edge gained `retrain_every` paired points (or any new
        point together with a new reference incumbent), or a new edge became
        learnable."""
        if not self.is_fitted:
            return True
        d = self.data
        for a, b in d.edges(self.opt.n_min_edge):
            n_now = len(d.paired_ids(a, b, self.outputs))
            n_fit = self._fit_counts.get((a, b))
            if n_fit is None:
                return True
            grown = n_now - n_fit
            if grown >= self.opt.retrain_every or (new_incumbent and grown > 0):
                return True
        return False

    def maybe_refit(self, new_incumbent: bool = False) -> bool:
        if self.needs_refit(new_incumbent):
            self.fit()
            return True
        return False

    # ------------------------------------------------------------- graph/paths
    def paths(self, start: str) -> list[Path]:
        """Simple paths from `start` to the reference with at most max_hops edges."""
        if start in self._path_cache:
            return self._path_cache[start]
        ref, out = self.reference, []

        def dfs(node, path):
            if node == ref:
                out.append(tuple(path))
                return
            if len(path) - 1 >= self.opt.max_hops:
                return
            for nxt in self._adj.get(node, []):
                if nxt not in path:
                    path.append(nxt)
                    dfs(nxt, path)
                    path.pop()

        dfs(start, [start])
        self._path_cache[start] = out
        return out

    def _edge_pred(self, xu: np.ndarray, cache: dict, e, q):
        key = (e, q)
        if key not in cache:
            mu, sd = self.edges[e].mixtures[q].predict(xu)
            cache[key] = (float(mu[0]), float(sd[0]))
        return cache[key]

    def _path_stats(self, xu, cache, path: Path, q: str) -> tuple[float, float, float]:
        """(sum of oriented means, std, agreement product) along a path."""
        mean, var, sd_sum, agr = 0.0, 0.0, 0.0, 1.0
        for u, v in pairwise(path):
            e, sign = self._orient(u, v)
            mu, sd = self._edge_pred(xu, cache, e, q)
            mean += sign * mu
            var += sd * sd
            sd_sum += sd
            agr *= self.agreements[e][q]
        sigma = sd_sum if self.opt.variance_rule == "conservative" else np.sqrt(var)
        return mean, float(sigma), agr

    def path_score(self, agr: float, sigma: float, q: str, source: str) -> float:
        """S = A^alpha (1 + sigma/sigma_ref)^-beta (c_ref/c_s)^gamma."""
        o = self.opt
        c_ratio = self.data.cost(self.reference) / self.data.cost(source)
        return (agr ** o.relevance) * (1.0 + sigma / self.sigma_ref[q]) ** (-o.confidence) \
            * c_ratio ** o.acceleration

    def _best_paths(self, xu, cache, source, delta_ratio=None):
        """Best path per output for `source`; None if some output has none."""
        best: dict[str, tuple[float, Path, float]] = {}
        cand = self.paths(source)
        if not cand:
            return None
        for q in self.outputs:
            top = None
            for p in cand:
                _, sigma, agr = self._path_stats(xu, cache, p, q)
                if self.opt.mesh_guard and delta_ratio is not None:
                    limit = self.opt.mesh_accuracy * self.sigma_ref[q] * delta_ratio ** self.opt.mesh_rate
                    if sigma > limit:
                        continue
                s = self.path_score(agr, sigma, q, source)
                if top is None or s > top[0]:
                    top = (s, p, sigma)
            if top is None:
                return None
            best[q] = top
        return best

    # ---------------------------------------------------------------- select
    def select(self, x, delta_ratio: float | None = None) -> Selection:
        """Choose the source to evaluate at x (no evaluation needed).

        delta_ratio = Delta_k / Delta_0 is used only when the optional
        mesh-tied guard is on.
        """
        ref = self.reference
        if not self.is_fitted:
            return Selection(ref, 1.0, {q: (ref,) for q in self.outputs},
                             {q: 0.0 for q in self.outputs}, {ref: 1.0})
        xu = self._unit(self._vec(x))
        cache: dict = {}
        scores = {ref: 1.0}
        info = {ref: ({q: (ref,) for q in self.outputs}, {q: 0.0 for q in self.outputs})}
        for s in self.data.source_names:
            if s == ref:
                continue
            best = self._best_paths(xu, cache, s, delta_ratio)
            if best is None:
                continue
            scores[s] = min(v[0] for v in best.values())
            info[s] = ({q: v[1] for q, v in best.items()}, {q: v[2] for q, v in best.items()})
        top = max(scores, key=lambda s: (scores[s], -self.data.cost(s)))
        return Selection(top, scores[top], info[top][0], info[top][1], scores)

    # --------------------------------------------------------------- rectify
    def rectify(self, x, source: str, y_source: Mapping[str, float],
                paths: dict[str, Path] | None = None) -> tuple[dict[str, float], dict[str, float]]:
        """Rectified reference prediction (means) and its std, per output."""
        if source == self.reference:
            return ({q: float(y_source[q]) for q in self.outputs}, {q: 0.0 for q in self.outputs})
        xu = self._unit(self._vec(x))
        cache: dict = {}
        if paths is None:
            best = self._best_paths(xu, cache, source)
            if best is None:
                raise ValueError(f"No path from '{source}' to the reference")
            paths = {q: v[1] for q, v in best.items()}
        y_hat, sig = {}, {}
        for q in self.outputs:
            mean, sigma, _ = self._path_stats(xu, cache, paths[q], q)
            y_hat[q] = float(y_source[q]) - mean
            sig[q] = sigma
        return y_hat, sig

    def sample(self, x, source: str, y_source: Mapping[str, float],
               paths: dict[str, Path]) -> dict[str, np.ndarray]:
        """N predictive samples of the reference outputs (common random numbers)."""
        xu = self._unit(self._vec(x))
        out = {}
        for q in self.outputs:
            total = np.full(self.opt.n_samples, float(y_source[q]))
            p = paths[q]
            for u, v in pairwise(p):
                e, sign = self._orient(u, v)
                draws = self.edges[e].mixtures[q].ppf(xu, self._crn[(e, q)][None, :])[0]
                total -= sign * draws
            out[q] = total
        return out

    # ---------------------------------------------------------------- assess
    def _useful(self, Y: dict[str, np.ndarray], reference: Reference) -> np.ndarray:
        F = np.column_stack([np.atleast_1d(Y[q]) for q in self.objectives])
        if self.constraints:
            G = np.column_stack([np.atleast_1d(Y[q]) for q in self.constraints])
            h = self.violation(G)
        else:
            h = np.zeros(F.shape[0])
        if isinstance(reference, SOReference):
            if len(self.objectives) != 1:
                raise ValueError("SOReference requires exactly one objective")
            return useful_so(F[:, 0], h, reference)
        return useful_mo(F, h, reference)

    def _guards(self, xu, paths, y_source, reference) -> list[str]:
        o, guards = self.opt, []
        used = {self._orient(u, v)[0] for p in paths.values() for u, v in pairwise(p)}
        for e in sorted(used):
            for q in self.outputs:
                mix = self.edges[e].mixtures[q]
                if mix.constant:
                    continue
                if len(mix.fitted) < o.min_members:
                    guards.append(f"members:{e[0]}-{e[1]}:{q}")
                if mix.nearest_distance(xu)[0] > o.extrapolation_factor * mix.h:
                    guards.append(f"extrapolation:{e[0]}-{e[1]}")
                    break
        # contested: members with a material weight disagree on usefulness
        heavy = set()
        for e in used:
            for q in self.outputs:
                mix = self.edges[e].mixtures[q]
                for j, m in enumerate(mix.fitted):
                    if mix.weights[j] >= o.contested_weight:
                        heavy.add(m)
        if len(heavy) >= 2:
            verdicts = set()
            cache: dict = {}
            for m in sorted(heavy):
                Y = {}
                for q in self.outputs:
                    val = float(y_source[q])
                    p = paths[q]
                    for u, v in pairwise(p):
                        e, sign = self._orient(u, v)
                        mix = self.edges[e].mixtures[q]
                        mm = mix.member_means(xu)
                        j = mix.fitted.index(m) if m in mix.fitted else -1
                        if j >= 0 and mix.weights[j] >= o.contested_weight:
                            val -= sign * float(mm[m][0])
                        else:
                            val -= sign * self._edge_pred(xu, cache, e, q)[0]
                    Y[q] = np.array([val])
                verdicts.add(bool(self._useful(Y, reference)[0]))
            if len(verdicts) > 1:
                guards.append("contested")
        return guards

    def assess(self, x, source: str, y_source: Mapping[str, float], reference: Reference,
               selection: Selection | None = None, keep_samples: bool = True) -> Decision:
        """Probability that the candidate improves the search, and the verdict.

        verdict: 'reference' if `source` is the reference; 'reject' if
        P(useful) < u_min and no guard fires (no reference evaluation
        needed); 'verify' otherwise (evaluate the reference).
        """
        xv = self._vec(x)
        ys = {q: float(y_source[q]) for q in self.outputs}
        if source == self.reference:
            dec = Decision(xv, source, {q: (source,) for q in self.outputs}, ys, dict(ys),
                           {q: 0.0 for q in self.outputs}, float("nan"), [], "reference")
            self.decisions.append(dec)
            return dec
        xu = self._unit(xv)
        if selection is not None and selection.source == source:
            paths = selection.paths
        else:
            best = self._best_paths(xu, {}, source)
            if best is None:
                raise ValueError(f"No path from '{source}' to the reference")
            paths = {q: v[1] for q, v in best.items()}
        y_hat, sig = self.rectify(xv, source, ys, paths)
        S = self.sample(xv, source, ys, paths)
        if self.opt.decision == "mean":
            # ablation: usefulness of the rectified mean only (u is 0 or 1)
            u = float(self._useful({q: np.array([y_hat[q]]) for q in self.outputs}, reference)[0])
        else:
            u = float(np.mean(self._useful(S, reference)))
        guards = self._guards(xu, paths, ys, reference)
        verdict = "reject" if (u < self.opt.u_min and not guards) else "verify"
        dec = Decision(xv, source, paths, ys, y_hat, sig, u, guards, verdict,
                       S if keep_samples else None)
        self.decisions.append(dec)
        return dec

    # ------------------------------------------------------------ bookkeeping
    def update(self, x, source: str, values: Mapping[str, float]) -> int:
        """Add evaluated responses of `source` at x; returns the point id."""
        return self.data.add(x, source, values)

    def record_prediction(self, decision: Decision) -> int:
        """Store the rectified means of a rejected candidate (never trained on)."""
        return self.data.add(decision.x, self.reference, decision.y_hat, is_predicted=True)

    def register_outcome(self, decision: Decision, y_ref: Mapping[str, float],
                         reference: Reference) -> dict:
        """Log the verified outcome of an assessed candidate (calibration data)."""
        Y = {q: np.array([float(y_ref[q])]) for q in self.outputs}
        useful = bool(self._useful(Y, reference)[0])
        pit = {}
        if decision.samples is not None:
            pit = {q: float(np.mean(decision.samples[q] <= y_ref[q])) for q in self.outputs}
        z = {q: (float(y_ref[q]) - decision.y_hat[q]) / decision.sigma[q]
             for q in self.outputs if decision.sigma[q] > 0}
        rec = {"u": decision.u, "useful": useful, "verdict": decision.verdict,
               "guards": list(decision.guards), "pit": pit, "z": z, "epoch": self.epoch}
        self.outcomes.append(rec)
        return rec

    def calibration_summary(self) -> dict:
        """Miss rate among verified useful outcomes and coverage of +-2 sigma."""
        useful = [r for r in self.outcomes if r["useful"]]
        miss = [r["u"] < self.opt.u_min for r in useful]
        zs = [abs(v) for r in self.outcomes for v in r["z"].values()]
        return {"n_outcomes": len(self.outcomes), "n_useful": len(useful),
                "miss_rate": float(np.mean(miss)) if miss else float("nan"),
                "coverage_2sigma": float(np.mean(np.array(zs) <= 2.0)) if zs else float("nan")}

    # ------------------------------------------------------------ diagnostics
    def closure(self, X) -> dict[str, dict]:
        """Closure residuals z_C over all 3-cycles at points X (Lemma 1).

        Returns per output the largest |z| and the cycles above closure_tol.
        """
        Xu = self._unit(X)
        out = {}
        nodes = self.data.source_names
        for q in self.outputs:
            worst, flagged = 0.0, []
            for a, b, c in combinations(nodes, 3):
                cyc = [(a, b), (b, c), (c, a)]
                if not all(self._orient(u, v)[0] in self.edges for u, v in cyc):
                    continue
                r = np.zeros(len(Xu))
                var = np.zeros(len(Xu))
                for u, v in cyc:
                    e, sign = self._orient(u, v)
                    mu, sd = self.edges[e].mixtures[q].predict(Xu)
                    r += sign * mu
                    var += sd ** 2
                z = np.abs(r) / np.sqrt(np.maximum(var, 1e-300))
                zmax = float(z.max()) if z.size else 0.0
                worst = max(worst, zmax)
                if zmax > self.opt.closure_tol:
                    flagged.append((a, b, c))
            out[q] = {"max_abs_z": worst, "flagged": flagged}
        return out
