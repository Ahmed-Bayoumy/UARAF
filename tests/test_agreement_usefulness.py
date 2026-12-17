import numpy as np
import pytest

from UARAF import (
    MOReference,
    SOReference,
    agreement,
    gamma_indicator,
    kendall_lower_bound,
    kendall_tau,
    largest_gap,
    squared_violation,
    useful_mo,
    useful_so,
)


# ------------------------------------------------------------------ agreement
def test_kendall_identical_and_reversed():
    y = np.arange(10.0)
    assert kendall_tau(y, y) == 1.0
    assert kendall_tau(y, -y) == pytest.approx(-1.0)
    assert kendall_lower_bound(y, y) == 1.0


def test_lower_bound_tightens_with_data():
    rng = np.random.default_rng(0)
    lb = []
    for n in (10, 100, 1000):
        x = rng.standard_normal(n)
        y = x + 0.5 * rng.standard_normal(n)
        lb.append(kendall_tau(x, y) - kendall_lower_bound(x, y))
    assert lb[0] > lb[1] > lb[2] > 0


def test_agreement_floor_and_range():
    assert agreement(-1.0, 0.4) == 0.4
    assert agreement(1.0, 0.4) == 1.0
    assert agreement(0.2, 0.4) == pytest.approx(0.6)


# ------------------------------------------------------------- SO usefulness
def test_squared_violation():
    np.testing.assert_allclose(squared_violation(np.array([[-1.0, 2.0], [0.5, 0.0]])), [4.0, 0.25])
    assert squared_violation(np.zeros((3, 0))).shape == (3,)


def test_useful_so_feasible_and_barrier():
    ref = SOReference(f_feasible=1.0, f_infeasible=0.5, h_infeasible=0.2, h_max=1.0)
    f = np.array([0.9, 1.1, 0.4, 0.6, 0.0, 0.0])
    h = np.array([0.0, 0.0, 0.2, 0.1, 2.0, 0.3])
    # feasible better | feasible worse | dominates inf. incumbent | improves h | above h_max | worse h
    np.testing.assert_array_equal(useful_so(f, h, ref), [True, False, True, True, False, False])


def test_restoration_phase_any_feasible_is_useful():
    ref = SOReference()
    assert useful_so(np.array([1e9]), np.array([0.0]), ref)[0]


# ------------------------------------------------------------- MO usefulness
def test_gamma_matches_definition():
    F = np.array([[0.0, 4.0], [1.0, 2.0], [3.0, 1.0], [4.0, 0.0]])
    G = gamma_indicator(F)
    # objective 1 sorted: 0,1,3,4 (span 4) -> [2*1/4, (3-0)/4, (4-1)/4, 2*1/4]
    np.testing.assert_allclose(G[:, 0], [0.5, 0.75, 0.75, 0.5])
    # objective 2 sorted: 0,1,2,4 (span 4) -> point order (4,3,2,1)
    np.testing.assert_allclose(G[:, 1], [2 * 2 / 4, (4 - 1) / 4, (2 - 0) / 4, 2 * 1 / 4])
    assert largest_gap(F) == pytest.approx(1.0)


def test_useful_mo_cases():
    front = np.array([[0.0, 4.0], [1.0, 2.0], [3.0, 1.0], [4.0, 0.0]])
    ref = MOReference(front=front, h_max=1.0)
    F = np.array([
        [0.5, 1.5],   # dominates (1,2)
        [-1.0, 5.0],  # extends objective 1
        [0.4, 3.0],   # indifferent, splits the largest gap (between (0,4) and (1,2))
        [3.6, 0.6],   # indifferent, splits a small gap
        [2.0, 3.0],   # dominated
        [1.0, 2.0],   # equal to a front point
    ])
    h = np.zeros(len(F))
    np.testing.assert_array_equal(useful_mo(F, h, ref), [True, True, True, False, False, False])


def test_useful_mo_small_front_accepts_any_nondominated():
    ref = MOReference(front=np.array([[0.0, 1.0], [1.0, 0.0]]))
    F = np.array([[0.9, 0.9], [0.5, 0.5], [2.0, 2.0]])
    np.testing.assert_array_equal(useful_mo(F, np.zeros(3), ref), [True, True, False])


def test_useful_mo_infeasible_rule():
    ref = MOReference(front=np.array([[0.0, 1.0]]), f_infeasible=np.array([0.0, 0.0]),
                      h_infeasible=0.5, h_max=1.0)
    F = np.array([[5.0, 5.0], [-1.0, -1.0], [5.0, 5.0]])
    h = np.array([0.4, 0.5, 2.0])
    np.testing.assert_array_equal(useful_mo(F, h, ref), [True, True, False])


def test_infinite_violation_is_never_useful():
    so = SOReference(h_max=np.inf)
    assert not useful_so(np.array([-1e9]), np.array([np.inf]), so)[0]
    mo = MOReference(front=np.zeros((0, 2)), h_max=np.inf)
    assert not useful_mo(np.array([[-1.0, -1.0]]), np.array([np.inf]), mo)[0]
