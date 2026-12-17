import numpy as np
import pytest

from UARAF import EdgeModel, InadequacyMixture


def f(X):
    return np.sin(5 * X[:, 0]) * X[:, 1] + 0.5 * X[:, 0]


@pytest.fixture
def fitted():
    rng = np.random.default_rng(1)
    X = rng.random((60, 2))
    d = f(X) + 0.05 * rng.standard_normal(60)
    return InadequacyMixture().fit(X, d), rng


def test_weights_are_a_distribution_with_floor(fitted):
    m, _ = fitted
    assert m.fitted == ["gp", "tps", "bpoly"]
    assert m.weights.sum() == pytest.approx(1.0)
    assert np.all(m.weights >= 0.02 - 1e-12)
    assert np.all((m.scales >= 0.3) & (m.scales <= 10))


def test_accuracy_and_calibration(fitted):
    m, rng = fitted
    Xt = rng.random((3000, 2))
    yt = f(Xt) + 0.05 * rng.standard_normal(3000)
    mu, sd = m.predict(Xt)
    z = (yt - mu) / sd
    assert np.sqrt(np.mean((yt - mu) ** 2)) < 0.1
    assert 0.9 <= np.mean(np.abs(z) < 2) <= 1.0


def test_ppf_inverts_cdf(fitted):
    m, rng = fitted
    X = rng.random((4, 2))
    U = rng.random((4, 300))
    np.testing.assert_allclose(m.cdf(X, m.ppf(X, U)), U, atol=1e-9)


def test_moments_match_samples(fitted):
    m, rng = fitted
    x = rng.random((1, 2))
    s = m.ppf(x, rng.random((1, 200000)))[0]
    mu, sd = m.predict(x)
    assert s.mean() == pytest.approx(mu[0], abs=3 * sd[0] / np.sqrt(2e5) + 1e-6)
    assert s.std() == pytest.approx(sd[0], rel=0.02)


def test_constant_inadequacy_has_zero_uncertainty():
    X = np.random.default_rng(0).random((20, 2))
    m = InadequacyMixture().fit(X, np.full(20, 2.5))
    mu, sd = m.predict(X[:3])
    assert m.constant
    np.testing.assert_allclose(mu, 2.5)
    np.testing.assert_allclose(sd, 0.0)


def test_sigma_floor_is_applied():
    rng = np.random.default_rng(3)
    X = rng.random((30, 2))
    m = InadequacyMixture(sigma_floor=0.7).fit(X, X[:, 0] * 2.0)
    assert np.all(m.predict(X)[1] >= 0.7 - 1e-12)


def test_copula_recovers_output_correlation():
    rng = np.random.default_rng(4)
    X = rng.random((80, 2))
    noise = rng.standard_normal(80)
    d1 = f(X) + 0.05 * noise
    d2 = 2 * f(X) + 0.1 * noise + 0.01 * rng.standard_normal(80)
    e = EdgeModel("a", "b", ["y1", "y2"], ["gp", "tps", "bpoly"]).fit({"y1": (X, d1), "y2": (X, d2)})
    C = e.chol @ e.chol.T
    assert C[0, 1] > 0.5
    U = e.correlate(rng.random((5000, 2)))
    assert np.all((U > 0) & (U < 1))


def test_scores_of_a_calibrated_gaussian():
    from UARAF.diagnostics import score_predictions
    rng = np.random.default_rng(0)
    y = rng.standard_normal(20000)
    s = score_predictions(y, np.zeros_like(y), np.ones_like(y))
    assert s["cov2"] == pytest.approx(0.954, abs=0.01)
    assert s["crps"] == pytest.approx(1 / np.sqrt(np.pi), abs=0.01)  # E|X-Y| - E|X-X'|/2


def test_optional_nn_member():
    pytest.importorskip("torch")
    from UARAF.members import NNEnsemble
    rng = np.random.default_rng(0)
    X = rng.random((30, 2))
    y = np.sin(3 * X[:, 0]) + X[:, 1]
    y = (y - y.mean()) / y.std()
    m = NNEnsemble(n_members=2, hidden=16, epochs=150, folds=3)
    assert m.fit(X, y)
    mu, sd = m.loo()
    assert mu.shape == sd.shape == (30,) and np.all(sd > 0)
    mix = InadequacyMixture(members=("gp", "nn")).fit(X, y)
    assert "nn" in mix.fitted and mix.weights.sum() == pytest.approx(1.0)
