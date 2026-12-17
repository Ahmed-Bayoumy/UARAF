import numpy as np
import pytest
from conftest import constraint, rosen

from UARAF import (
    UARAF,
    MOReference,
    MultisourceDataset,
    SOReference,
    Source,
    UARAFOptions,
)


def fitted(ds, **opts):
    return UARAF(ds, ["f"], ["g"], lower=[-2, -2], upper=[2, 2],
                 options=UARAFOptions(**opts)).fit()


def evaluate(funcs, s, x):
    x2 = np.atleast_2d(x)
    return {"f": float(funcs[s](x2)[0]), "g": float(constraint(x2)[0])}


def test_complete_graph_and_paths(rosen_problem):
    ds, _ = rosen_problem
    u = fitted(ds)
    assert len(u.edges) == 10
    paths = u.paths("lf1")
    assert ("lf1", "hf") in paths
    assert all(p[0] == "lf1" and p[-1] == "hf" and len(p) - 1 <= 3 for p in paths)
    assert len(set(paths)) == len(paths)


def test_rectification_sign_and_accuracy(rosen_problem):
    """The rectified prediction must move the cheap value toward the reference."""
    ds, funcs = rosen_problem
    u = fitted(ds)
    rng = np.random.default_rng(5)
    raw, rect = [], []
    for x in rng.uniform(-1.8, 1.8, (60, 2)):
        for s in ("lf1", "lf2", "lf3", "lf4"):
            ys = evaluate(funcs, s, x)
            yh, sd = u.rectify(x, s, ys, {q: (s, "hf") for q in u.outputs})
            truth = rosen(x)[0]
            raw.append(ys["f"] - truth)
            rect.append(yh["f"] - truth)
            assert sd["g"] == 0.0  # identical constraint across sources
    assert np.sqrt(np.mean(np.square(rect))) < 0.1 * np.sqrt(np.mean(np.square(raw)))


def test_multi_hop_rectification_is_consistent(rosen_problem):
    ds, funcs = rosen_problem
    u = fitted(ds)
    x = np.array([0.3, -0.7])
    ys = evaluate(funcs, "lf4", x)
    direct, sd1 = u.rectify(x, "lf4", ys, {q: ("lf4", "hf") for q in u.outputs})
    hop, sd2 = u.rectify(x, "lf4", ys, {q: ("lf4", "lf2", "hf") for q in u.outputs})
    assert direct["f"] == pytest.approx(rosen(x)[0], abs=0.2)
    assert hop["f"] == pytest.approx(rosen(x)[0], abs=0.3)
    assert sd2["f"] >= sd1["f"] * 0.5  # variance accumulates along the path


def test_selection_prefers_cheap_adequate_source_and_reference_baseline(rosen_problem):
    ds, _ = rosen_problem
    u = fitted(ds)
    sel = u.select([0.1, 0.2])
    assert sel.scores["hf"] == 1.0
    assert sel.source != "hf" and sel.score > 1.0
    assert set(sel.paths) == {"f", "g"}
    # with the cost exponent at zero and confidence high, the reference wins
    u2 = fitted(ds, acceleration=0.0, confidence=5.0)
    assert u2.select([0.1, 0.2]).source == "hf"


def test_path_choice_does_not_favour_long_paths(rosen_problem):
    ds, _ = rosen_problem
    u = fitted(ds)
    sel = u.select([0.0, 0.0])
    assert len(sel.paths["f"]) - 1 <= 2


def test_assess_rejects_clear_non_improvement_and_verifies_improvement(rosen_problem):
    ds, funcs = rosen_problem
    u = fitted(ds)
    ref = SOReference(f_feasible=1.0, h_max=1.0)
    bad = np.array([-1.8, 1.9])     # f ~ 187, clearly worse
    good = np.array([0.7, 0.49])    # f ~ 0.09, feasible improvement
    for x, verdict in ((bad, "reject"), (good, "verify")):
        sel = u.select(x)
        dec = u.assess(x, sel.source, evaluate(funcs, sel.source, x), ref, sel)
        assert dec.verdict == verdict
        assert 0.0 <= dec.u <= 1.0 and dec.samples["f"].shape == (2048,)


def test_reference_source_needs_no_assessment(rosen_problem):
    ds, funcs = rosen_problem
    u = fitted(ds)
    x = np.array([0.5, 0.5])
    dec = u.assess(x, "hf", evaluate(funcs, "hf", x), SOReference())
    assert dec.verdict == "reference" and dec.y_hat["f"] == pytest.approx(rosen(x)[0])


def test_common_random_numbers_make_assessment_deterministic(rosen_problem):
    ds, funcs = rosen_problem
    u = fitted(ds)
    x = np.array([0.9, 0.85])
    ref = SOReference(f_feasible=0.05, h_max=1.0)
    ys = evaluate(funcs, "lf4", x)
    a = u.assess(x, "lf4", ys, ref).u
    b = u.assess(x, "lf4", ys, ref).u
    assert a == b


def test_refit_schedule_and_outcomes(rosen_problem):
    ds, funcs = rosen_problem
    u = fitted(ds, retrain_every=3)
    assert not u.needs_refit()
    rng = np.random.default_rng(9)
    for x in rng.uniform(-2, 2, (3, 2)):
        for s in funcs:
            u.update(x, s, evaluate(funcs, s, x))
    assert u.needs_refit()
    epoch = u.epoch
    assert u.maybe_refit() and u.epoch == epoch + 1
    ref = SOReference(f_feasible=1.0, h_max=1.0)
    x = np.array([0.7, 0.49])
    dec = u.assess(x, "lf4", evaluate(funcs, "lf4", x), ref)
    rec = u.register_outcome(dec, evaluate(funcs, "hf", x), ref)
    assert rec["useful"] and 0.0 <= rec["pit"]["f"] <= 1.0
    assert u.calibration_summary()["n_outcomes"] == 1


def test_record_prediction_not_used_for_training(rosen_problem):
    ds, funcs = rosen_problem
    u = fitted(ds)
    x = np.array([-1.8, 1.9])
    dec = u.assess(x, "lf4", evaluate(funcs, "lf4", x), SOReference(f_feasible=1.0))
    n_before = len(ds.evaluated("hf", "f")[1])
    u.record_prediction(dec)
    assert len(ds.evaluated("hf", "f")[1]) == n_before
    assert ds.to_frame()["is_predicted"].any()


def test_closure_diagnostic_is_small_for_consistent_edges(rosen_problem):
    ds, _ = rosen_problem
    u = fitted(ds)
    res = u.closure(np.random.default_rng(3).uniform(-1.5, 1.5, (30, 2)))
    assert res["f"]["max_abs_z"] < u.opt.closure_tol and not res["f"]["flagged"]


def test_bi_objective_with_five_inputs():
    """Inputs of any dimension (the legacy MLP was fixed at two)."""
    rng = np.random.default_rng(0)
    d = 5
    srcs = [Source("mda3", 3, 1.0), Source("mda2", 2, 0.2), Source("mda1", 1, 0.05)]
    w = rng.standard_normal(d)

    def run(s, x):
        f1 = np.sum((x - 0.3) ** 2)
        f2 = np.sum((x + 0.3) ** 2)
        bias = {"mda3": 0.0, "mda2": 0.1 * np.sin(x @ w), "mda1": 0.3 * np.cos(x @ w) + 0.1}[s]
        return {"f1": f1 + bias, "f2": f2 - bias, "g": x[0] - 0.9}

    ds = MultisourceDataset(srcs, [f"x{i}" for i in range(d)], ["f1", "f2", "g"])
    for x in rng.uniform(-1, 1, (40, d)):
        for s in ("mda1", "mda2", "mda3"):
            ds.add(x, s, run(s, x))
    u = UARAF(ds, ["f1", "f2"], ["g"], lower=-np.ones(d), upper=np.ones(d)).fit()
    front = np.array([[run("mda3", np.full(d, t))["f1"], run("mda3", np.full(d, t))["f2"]]
                      for t in (-0.3, 0.0, 0.1, 0.2, 0.3)])  # wide gap on one side
    ref = MOReference(front=front, h_max=1.0)
    x_far = np.full(d, 0.85)  # feasible and dominated by the front
    sel = u.select(x_far)
    dec = u.assess(x_far, sel.source, run(sel.source, x_far), ref, sel)
    assert dec.verdict in ("reject", "verify") and dec.u < 0.05
    # a point whose true (reference) response is useful by the gap rule
    from UARAF import useful_mo
    grid = [np.full(d, t) for t in np.linspace(-0.6, 0.6, 61)]
    truth = np.array([[run("mda3", x)["f1"], run("mda3", x)["f2"]] for x in grid])
    ok = useful_mo(truth, np.zeros(len(grid)), ref)
    not_dom = [i for i in np.flatnonzero(ok)
               if not np.any(truth[i] < front.min(axis=0))]  # diversity, not extension
    assert not_dom
    x_mid = grid[not_dom[0]]
    sel = u.select(x_mid)
    dec = u.assess(x_mid, sel.source, run(sel.source, x_mid), ref, sel)
    assert dec.u > 0.5


def test_options_validation():
    with pytest.raises(ValueError):
        UARAFOptions(u_min=0.0)
    with pytest.raises(ValueError):
        UARAFOptions(variance_rule="bogus")
    with pytest.raises(ValueError):
        UARAFOptions(relevance=-1)


def test_mean_only_decision_ablation(rosen_problem):
    ds, funcs = rosen_problem
    u = fitted(ds, decision="mean")
    ref = SOReference(f_feasible=1.0, h_max=1.0)
    x = np.array([0.7, 0.49])
    dec = u.assess(x, "lf4", evaluate(funcs, "lf4", x), ref)
    assert dec.u in (0.0, 1.0) and dec.verdict == "verify"
    x = np.array([-1.8, 1.9])
    assert u.assess(x, "lf4", evaluate(funcs, "lf4", x), ref).verdict == "reject"
    with pytest.raises(ValueError):
        UARAFOptions(decision="bogus")
