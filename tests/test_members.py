import numpy as np
import pytest

from UARAF.members import (
    BayesianPolynomial,
    GaussianProcess,
    ThinPlateSpline,
    _poly_features,
)


@pytest.fixture
def data():
    rng = np.random.default_rng(0)
    X = rng.random((25, 3))
    y = np.sin(4 * X[:, 0]) + X[:, 1] ** 2 - X[:, 2] + 0.01 * rng.standard_normal(25)
    return X, (y - y.mean()) / y.std()


def test_gp_loo_is_exact(data):
    X, y = data
    gp = GaussianProcess()
    assert gp.fit(X, y)
    mu, sd = gp.loo()
    for i in range(len(y)):
        m = np.arange(len(y)) != i
        g = GaussianProcess()
        g._theta, g._ard = gp._theta, gp._ard
        g._finalize(X[m], y[m])
        p, s = g.predict(X[i:i + 1])
        assert p[0] == pytest.approx(mu[i], abs=1e-8)
        assert s[0] == pytest.approx(sd[i], abs=1e-6)


def test_bpoly_loo_is_exact(data):
    X, y = data
    bp = BayesianPolynomial()
    assert bp.fit(X, y)
    mu, sd = bp.loo()
    for i in range(len(y)):
        m = np.arange(len(y)) != i
        Phi = _poly_features(2 * X[m] - 1, bp.kind)
        S = np.linalg.inv(bp._a * np.eye(Phi.shape[1]) + bp._b * Phi.T @ Phi)
        mean = bp._b * S @ Phi.T @ y[m]
        phi = _poly_features(2 * X[i:i + 1] - 1, bp.kind)[0]
        assert phi @ mean == pytest.approx(mu[i], abs=1e-9)
        assert np.sqrt(1 / bp._b + phi @ S @ phi) == pytest.approx(sd[i], abs=1e-9)


def test_tps_loo_is_exact(data):
    X, y = data
    tp = ThinPlateSpline()
    assert tp.fit(X, y)
    mu, _ = tp.loo()
    for i in range(len(y)):
        m = np.arange(len(y)) != i
        t = ThinPlateSpline()
        assert t.fit(X[m], y[m])
        assert t.predict(X[i:i + 1])[0][0] == pytest.approx(mu[i], abs=1e-8)


@pytest.mark.parametrize("cls", [GaussianProcess, BayesianPolynomial, ThinPlateSpline])
def test_members_predict_and_refuse_too_few_points(cls, data):
    X, y = data
    m = cls()
    assert not m.fit(X[: m.min_points(3) - 1], y[: m.min_points(3) - 1]) or m.min_points(3) <= 1
    assert m.fit(X, y)
    mu, sd = m.predict(np.random.default_rng(1).random((7, 3)))
    assert mu.shape == sd.shape == (7,) and np.all(sd > 0)


def test_tps_uncertainty_grows_away_from_data(data):
    X, y = data
    tp = ThinPlateSpline()
    tp.fit(X, y)
    _, near = tp.predict(X[:1] + 1e-4)
    _, far = tp.predict(np.array([[3.0, 3.0, 3.0]]))
    assert far[0] >= near[0]


def test_gp_handles_higher_dimension():
    rng = np.random.default_rng(2)
    X = rng.random((40, 8))
    y = X @ rng.standard_normal(8)
    gp = GaussianProcess()
    assert gp.fit(X, (y - y.mean()) / y.std())
    assert gp._ard  # n >= 2 d -> one lengthscale per input
