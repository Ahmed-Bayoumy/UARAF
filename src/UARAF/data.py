# SPDX-License-Identifier: GPL-3.0-or-later
# Uncertainty-Aware Relative Adequacy Framework (UARAF)
# Copyright (C) Ahmed H. Bayoumy
"""Sources (MDA variants) and the paired multisource dataset.

Every stored response value is associated with the source that produced it,
the source's adequacy level and its cost. Values from the sources are paired
by design point, so the relative inadequacy between any two sources can be
formed wherever both were evaluated.
"""
from __future__ import annotations

from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from itertools import combinations

import numpy as np
import pandas as pd

__all__ = ["MultisourceDataset", "Source"]


@dataclass(frozen=True)
class Source:
    """A source of responses, e.g. one MDA variant.

    Attributes:
        name: unique identifier.
        level: adequacy (fidelity) level; higher means more adequate.
        cost: cost of one evaluation (any consistent unit).
        description: free text, e.g. the discipline models inside an MDA.
    """

    name: str
    level: float
    cost: float
    description: str = ""

    def __post_init__(self):
        if not self.name:
            raise ValueError("Source.name must be non-empty")
        if not np.isfinite(self.cost) or self.cost <= 0:
            raise ValueError(f"Source '{self.name}': cost must be positive")


class MultisourceDataset:
    """Paired responses of several sources at common design points.

    Args:
        sources: the registered sources.
        input_names: names of the design variables.
        output_names: names of the responses returned by every source.
        reference: name of the reference source; defaults to the one with
            the highest adequacy level.
        decimals: rounding used to recognise identical design points.
    """

    def __init__(self, sources: Sequence[Source], input_names: Sequence[str],
                 output_names: Sequence[str], reference: str | None = None,
                 decimals: int = 12):
        if len(sources) < 1:
            raise ValueError("At least one source is required")
        names = [s.name for s in sources]
        if len(set(names)) != len(names):
            raise ValueError("Source names must be unique")
        if len(set(input_names)) != len(input_names) or not input_names:
            raise ValueError("input_names must be unique and non-empty")
        if len(set(output_names)) != len(output_names) or not output_names:
            raise ValueError("output_names must be unique and non-empty")
        self.sources: dict[str, Source] = {s.name: s for s in sources}
        self.input_names: list[str] = list(input_names)
        self.output_names: list[str] = list(output_names)
        if reference is None:
            top = max(s.level for s in sources)
            tops = [s.name for s in sources if s.level == top]
            if len(tops) > 1:
                raise ValueError(
                    f"Several sources share the highest level {top}: {tops}; "
                    "pass `reference` explicitly")
            reference = tops[0]
        if reference not in self.sources:
            raise KeyError(f"Unknown reference source '{reference}'")
        self.reference: str = reference
        self.decimals = decimals
        self._x: list[np.ndarray] = []
        self._key_to_id: dict[tuple[float, ...], int] = {}
        # values[source][output][point_id] = value  (evaluated, i.e. not predicted)
        self._values: dict[str, dict[str, dict[int, float]]] = {
            s: {q: {} for q in self.output_names} for s in self.sources}
        # predicted (rectified) values, never used for training
        self._predicted: dict[str, dict[str, dict[int, float]]] = {
            s: {q: {} for q in self.output_names} for s in self.sources}

    # ------------------------------------------------------------------ basics
    @property
    def n_inputs(self) -> int:
        return len(self.input_names)

    @property
    def n_points(self) -> int:
        return len(self._x)

    @property
    def source_names(self) -> list[str]:
        """Source names ordered by adequacy level, then name (canonical order)."""
        return sorted(self.sources, key=lambda s: (self.sources[s].level, s))

    def cost(self, source: str) -> float:
        return self.sources[source].cost

    def _as_vector(self, x) -> np.ndarray:
        if isinstance(x, Mapping):
            missing = [k for k in self.input_names if k not in x]
            if missing:
                raise KeyError(f"Missing inputs {missing}")
            v = np.array([float(x[k]) for k in self.input_names])
        else:
            v = np.asarray(x, dtype=float).ravel()
        if v.size != self.n_inputs:
            raise ValueError(f"Expected {self.n_inputs} inputs, got {v.size}")
        if not np.all(np.isfinite(v)):
            raise ValueError("Inputs must be finite")
        return v

    def point_id(self, x, create: bool = False) -> int | None:
        """Stable integer id of a design point (None if unknown and not created)."""
        v = self._as_vector(x)
        key = tuple(np.round(v, self.decimals).tolist())
        pid = self._key_to_id.get(key)
        if pid is None and create:
            pid = len(self._x)
            self._key_to_id[key] = pid
            self._x.append(v.copy())
        return pid

    def x(self, point_id: int) -> np.ndarray:
        return self._x[point_id].copy()

    # ------------------------------------------------------------------ adding
    def add(self, x, source: str, values: Mapping[str, float],
            is_predicted: bool = False, replace: bool = True) -> int:
        """Store the responses of `source` at `x`; returns the point id.

        Non-finite values are rejected. Predicted values are kept apart from
        evaluated ones and are never used to learn inadequacies.
        """
        if source not in self.sources:
            raise KeyError(f"Unknown source '{source}'")
        unknown = [q for q in values if q not in self.output_names]
        if unknown:
            raise KeyError(f"Unknown outputs {unknown}")
        for q, val in values.items():
            if not np.isfinite(val):
                raise ValueError(f"Non-finite value for output '{q}'")
        pid = self.point_id(x, create=True)
        store = self._predicted if is_predicted else self._values
        for q, val in values.items():
            if not replace and pid in store[source][q]:
                continue
            store[source][q][pid] = float(val)
        return pid

    def add_frame(self, source: str, frame: pd.DataFrame) -> list[int]:
        """Add every row of a frame holding the inputs and (some) outputs."""
        outs = [q for q in self.output_names if q in frame.columns]
        ids = []
        for _, row in frame.iterrows():
            ids.append(self.add({k: row[k] for k in self.input_names}, source,
                                {q: row[q] for q in outs}))
        return ids

    # ----------------------------------------------------------------- queries
    def has(self, point_id: int, source: str, output: str) -> bool:
        return point_id in self._values[source][output]

    def value(self, point_id: int, source: str, output: str) -> float:
        return self._values[source][output][point_id]

    def evaluated(self, source: str, output: str) -> tuple[np.ndarray, np.ndarray]:
        """(X, y) of the evaluated values of one source and output."""
        d = self._values[source][output]
        ids = sorted(d)
        X = np.array([self._x[i] for i in ids]).reshape(len(ids), self.n_inputs)
        return X, np.array([d[i] for i in ids])

    def paired(self, a: str, b: str, output: str) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """(X, y_a, y_b) at the points where both sources were evaluated."""
        da, db = self._values[a][output], self._values[b][output]
        ids = sorted(set(da) & set(db))
        X = np.array([self._x[i] for i in ids]).reshape(len(ids), self.n_inputs)
        return X, np.array([da[i] for i in ids]), np.array([db[i] for i in ids])

    def paired_ids(self, a: str, b: str, outputs: Iterable[str] | None = None) -> list[int]:
        """Point ids where both sources hold every listed output."""
        outs = list(outputs) if outputs is not None else self.output_names
        common = None
        for q in outs:
            s = set(self._values[a][q]) & set(self._values[b][q])
            common = s if common is None else common & s
        return sorted(common or [])

    def inadequacy(self, a: str, b: str, output: str) -> tuple[np.ndarray, np.ndarray]:
        """(X, delta_ab) with delta_ab = y_a - y_b."""
        X, ya, yb = self.paired(a, b, output)
        return X, ya - yb

    def edges(self, n_min: int = 2) -> list[tuple[str, str]]:
        """Canonically ordered source pairs with at least n_min paired points
        for every output."""
        order = self.source_names
        return [(a, b) for a, b in combinations(order, 2)
                if len(self.paired_ids(a, b)) >= n_min]

    def to_frame(self, include_predicted: bool = True) -> pd.DataFrame:
        """Long table: one row per (point, source, output) value."""
        rows = []
        stores = [(self._values, False)]
        if include_predicted:
            stores.append((self._predicted, True))
        for store, flag in stores:
            for s, per_out in store.items():
                src = self.sources[s]
                for q, d in per_out.items():
                    for pid, val in d.items():
                        row = {"point_id": pid}
                        row.update(dict(zip(self.input_names, self._x[pid])))
                        row.update({"source": s, "adequacy_level": src.level,
                                    "cost": src.cost, "output": q, "value": val,
                                    "is_predicted": flag})
                        rows.append(row)
        cols = ["point_id", *self.input_names, "source", "adequacy_level", "cost",
                "output", "value", "is_predicted"]
        return pd.DataFrame(rows, columns=cols)
