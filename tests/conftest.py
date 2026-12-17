import numpy as np
import pytest

from UARAF import MultisourceDataset, Source


def rosen(X):
    X = np.atleast_2d(X)
    return np.sum(100.0 * (X[:, 1:] - X[:, :-1] ** 2) ** 2 + (1.0 - X[:, :-1]) ** 2, axis=1)


BIASES = [
    lambda X: 5 * np.sin(0.5 * X[:, 0]) * np.cos(0.5 * X[:, 1]),
    lambda X: -5 * np.sin(0.5 * X[:, 0]) * np.sin(0.5 * X[:, 1]),
    lambda X: 3 * np.cos(0.3 * X[:, 0]) * np.sin(0.7 * X[:, 1]),
    lambda X: -3 * np.cos(0.7 * X[:, 0]) * np.cos(0.3 * X[:, 1]),
]
COSTS = [0.5, 0.2, 0.1, 0.05]


def make_sources():
    funcs = {"hf": rosen}
    for i, b in enumerate(BIASES):
        funcs[f"lf{i + 1}"] = (lambda bb: (lambda X: rosen(X) + bb(np.atleast_2d(X))))(b)
    srcs = [Source("hf", 10, 1.0, "reference")] + [
        Source(f"lf{i + 1}", i, c) for i, c in enumerate(COSTS)]
    return srcs, funcs


def constraint(X):
    X = np.atleast_2d(X)
    return X[:, 0] + X[:, 1] - 1.5


@pytest.fixture
def rosen_problem():
    srcs, funcs = make_sources()
    ds = MultisourceDataset(srcs, ["x1", "x2"], ["f", "g"])
    rng = np.random.default_rng(0)
    X = rng.uniform(-2, 2, (40, 2))
    for s, fn in funcs.items():
        F = fn(X)
        G = constraint(X)
        for i, x in enumerate(X):
            ds.add(x, s, {"f": F[i], "g": G[i]})
    return ds, funcs
