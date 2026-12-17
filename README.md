# UARAF — Uncertainty-Aware Relative Adequacy Framework

UARAF manages several sources of the same responses (for example MDA variants
built from discipline models of different fidelity) during a design
optimization. It learns how every pair of sources differs, picks the cheapest
source that is adequate enough at a design, rectifies its responses toward the
reference source, and estimates the probability that the candidate improves
the search. Candidates that very likely do not improve it skip the expensive
reference evaluation; all incumbents and Pareto points stay reference-verified.

## Install

```bash
uv sync                     # install UARAF and its core dependencies
uv sync --extra nn          # include the optional neural-network ensemble (PyTorch)
uv sync --extra testing     # include pytest, flake8, and mypy
```

## Quick start

```python
import numpy as np
from UARAF import UARAF, MultisourceDataset, Source, SOReference

sources = [Source("mda3", level=3, cost=1.0),     # reference
           Source("mda2", level=2, cost=0.2),
           Source("mda1", level=1, cost=0.02)]
data = MultisourceDataset(sources, ["x1", "x2"], ["f", "g"])
for x in initial_design:
    for s in sources:
        data.add(x, s.name, run(s.name, x))          # {"f": ..., "g": ...}

uaraf = UARAF(data, objectives=["f"], constraints=["g"], lower=lb, upper=ub).fit()

sel = uaraf.select(x)                                 # source chosen before evaluating
y_s = run(sel.source, x)
ref = SOReference(f_feasible=f_best, h_max=h_max)     # reference-verified incumbents
dec = uaraf.assess(x, sel.source, y_s, ref, sel)
dec.u, dec.verdict                                    # P(useful), 'reject' | 'verify' | 'reference'
```

For several objectives pass `MOReference(front=F)`: a candidate is useful if it
dominates or extends the front, or reduces its largest normalized gap.

## Use from OMADS

OMADS (`mads.main`) hands candidate evaluation to UARAF when the input
dictionary has a `multisource` block; the main `evaluator` should be the
reference source:

```python
data["multisource"] = {
    "sources": {"mda3": {"blackbox": mda3}, "mda2": {"blackbox": mda2}, "mda1": {"blackbox": mda1}},
    "conf": {"reference": "mda3",
             "levels": {"mda3": 3, "mda2": 2, "mda1": 1},
             "costs": {"mda3": 1.0, "mda2": 0.2, "mda1": 0.02},
             "n_warmup": 10, "budget_mode": "cost", "save_dir": "./post"}}
out = mads.main(data)[0]
out["multisource"]   # evaluations per source, cost, decisions, calibration
```

Only reference evaluations enter the OMADS cache and barrier; rejected
candidates are logged in `UARAF_decisions.csv`. It works with `mads.main`,
`poll.main` and `search.main`, serial or with `"parallel_mode": True`.

In parallel mode each candidate becomes a chain of tasks (decision source,
UARAF decision, reference run and companions) taken by `np` workers as soon as
they are free, reference runs first. Idle workers are backfilled with
paired-data runs and with reference audits of rejected candidates (options
`backfill`, `audit_backfill`, `backfill_slack`); `out["multisource"]` reports
the worker utilization. On Windows, guard the script with
`if __name__ == "__main__":` and use module-level blackbox functions.

## Package layout

| Module | Content |
|---|---|
| `data` | `Source`, `MultisourceDataset` (paired responses per source) |
| `members` | Gaussian process, Bayesian polynomial, thin-plate spline, optional NN ensemble (all with exact or cross-validated LOO) |
| `mixture` | stacked, recalibrated mixture per inadequacy; Gaussian copula across responses |
| `agreement` | Kendall-tau lower bound and edge agreement |
| `usefulness` | single- and multi-objective usefulness (progressive barrier, gap indicator) |
| `manager` | `UARAF`: graph, paths, selection, rectification, sampling, decision, refit, diagnostics |
| `diagnostics` | NLL, CRPS, coverage, PIT |

## Tests

```bash
pytest -q
```

## License

GNU General Public License v3.0 or later (GPL-3.0-or-later), see [LICENSE](LICENSE).

## Citation

If you use UARAF, please cite the Zenodo release. The BibTeX citation is in
[CITATION.bib](CITATION.bib).
