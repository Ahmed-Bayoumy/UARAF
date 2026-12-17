import numpy as np
import pytest

from UARAF import MultisourceDataset, Source


def small():
    srcs = [Source("HF", 2, 10.0), Source("LF1", 1, 5.0), Source("LF2", 0, 3.0)]
    return MultisourceDataset(srcs, ["x1", "x2"], ["y", "c"])


def test_reference_defaults_to_highest_level():
    assert small().reference == "HF"


def test_tied_levels_require_explicit_reference():
    srcs = [Source("A", 1, 1.0), Source("B", 1, 2.0)]
    with pytest.raises(ValueError):
        MultisourceDataset(srcs, ["x"], ["y"])
    assert MultisourceDataset(srcs, ["x"], ["y"], reference="B").reference == "B"


def test_invalid_source_cost():
    with pytest.raises(ValueError):
        Source("A", 1, 0.0)


def test_point_ids_are_stable_and_shared():
    ds = small()
    p0 = ds.add([0.0, 1.0], "HF", {"y": 1.0, "c": 0.0})
    p1 = ds.add({"x1": 0.0, "x2": 1.0}, "LF1", {"y": 2.0, "c": 0.5})
    p2 = ds.add([0.5, 1.0], "HF", {"y": 3.0})
    assert p0 == p1 == 0 and p2 == 1 and ds.n_points == 2


def test_paired_and_inadequacy_sign():
    ds = small()
    for x, yh, yl in [([0, 0], 10.0, 11.0), ([1, 1], 20.0, 19.0), ([2, 2], 5.0, 5.0)]:
        ds.add(x, "HF", {"y": yh, "c": 0.0})
        ds.add(x, "LF1", {"y": yl, "c": 0.0})
    X, d = ds.inadequacy("HF", "LF1", "y")
    assert X.shape == (3, 2)
    np.testing.assert_allclose(d, [-1.0, 1.0, 0.0])  # delta_ab = y_a - y_b


def test_edges_need_all_outputs_and_canonical_order():
    ds = small()
    for x in ([0, 0], [1, 0], [0, 1]):
        ds.add(x, "HF", {"y": 1.0, "c": 1.0})
        ds.add(x, "LF2", {"y": 1.0, "c": 1.0})
        ds.add(x, "LF1", {"y": 1.0})          # missing 'c'
    assert ds.edges(n_min=3) == [("LF2", "HF")]  # ordered by level


def test_predicted_values_are_kept_apart():
    ds = small()
    ds.add([0, 0], "HF", {"y": 1.0, "c": 0.0}, is_predicted=True)
    _, y = ds.evaluated("HF", "y")
    assert len(y) == 0
    frame = ds.to_frame()
    assert frame["is_predicted"].all() and set(frame.columns) >= {
        "source", "adequacy_level", "cost", "output", "value"}


def test_rejects_bad_input():
    ds = small()
    with pytest.raises(ValueError):
        ds.add([0, np.nan], "HF", {"y": 1.0})
    with pytest.raises(ValueError):
        ds.add([0, 0], "HF", {"y": np.inf})
    with pytest.raises(KeyError):
        ds.add([0, 0], "nope", {"y": 1.0})
    with pytest.raises(KeyError):
        ds.add([0, 0], "HF", {"zz": 1.0})
