"""Contributions by the definition (every coalition enumerated), the ONNX export, missing values and thresholds."""
from __future__ import annotations

from itertools import combinations
from math import factorial

import numpy as np
import pytest

from cardiosense_ml.classical import trees as T


def leaf(v, n):
    return {"leaf_value": v, "leaf_count": n}


def split(f, t, left, right, default_left=True, missing="NaN"):
    n = sum(c.get("leaf_count", c.get("internal_count")) for c in (left, right))
    return {"split_feature": f, "threshold": t, "decision_type": "<=", "default_left": default_left, "missing_type": missing,
            "internal_count": n, "left_child": left, "right_child": right}


# the third tree splits twice on measurement 0 along one path; the fourth never splits
DUMPS = [{"tree_info": [
    {"tree_structure": split(0, 0.5, split(1, -1.0, leaf(0.3, 10), leaf(-0.2, 30)), split(2, 2.0, leaf(1.0, 5), leaf(0.1, 55), False))},
    {"tree_structure": split(3, 0.1, leaf(-0.7, 40), split(0, 1.5, leaf(0.2, 50), leaf(0.9, 10)), False)}]},
    {"tree_info": [
        {"tree_structure": split(0, 1.0, split(0, -1.0, leaf(2.0, 7), split(1, 0.0, leaf(-1.0, 13), leaf(0.4, 20))), leaf(-0.5, 60),
                                 missing="None")},
        {"tree_structure": leaf(0.25, 100)}]}]
X = np.array([[0, 0, 0, 0], [0.5, -1, 2, 0.1], [2, 3, 3, 3], [-2, -2, -2, -2], [np.nan, np.nan, np.nan, np.nan],
              [1.2, np.nan, 1, 0.2]], np.float32)


def known(t, x, s):
    """The tree's expected output when only the measurements in s are known."""
    if "leaf_value" in t:
        return t["leaf_value"]
    a, b, f = t["left_child"], t["right_child"], t["split_feature"]
    if f not in s:
        na, nb = (c.get("leaf_count", c.get("internal_count")) for c in (a, b))
        return (na * known(a, x, s) + nb * known(b, x, s)) / (na + nb)
    v = float(x[f])  # LightGBM compares in double precision
    if np.isnan(v):
        left = t["default_left"] if t["missing_type"] == "NaN" else 0.0 <= t["threshold"]
    else:
        left = v <= t["threshold"]
    return known(a if left else b, x, s)


def by_definition(dump, x, n=4):
    f = lambda s: sum(known(t["tree_structure"], x, s) for t in dump["tree_info"])
    phi = np.zeros(n)
    for i in range(n):
        rest = [j for j in range(n) if j != i]
        for k in range(n):
            for s in combinations(rest, k):
                phi[i] += factorial(k) * factorial(n - 1 - k) / factorial(n) * (f({*s, i}) - f(set(s)))
    return phi, f(set()), f(set(range(n)))


def test_contributions_are_the_shapley_values_by_definition():
    a = T.flatten(DUMPS)
    ex = T.Explainer(a, 4, 2)
    for x in X:
        got = ex(x)
        for k, d in enumerate(DUMPS):
            phi, base, full = by_definition(d, x)
            assert got[k] == pytest.approx(phi, abs=1e-12) and ex.bias[k] == pytest.approx(base, abs=1e-12)
            assert got[k].sum() + ex.bias[k] == pytest.approx(full, abs=1e-12)
            assert T.predict(a, x[None], 2)[0, k] == pytest.approx(full, abs=1e-12)


def test_the_onnx_export_takes_the_same_turns():
    from cardiosense_ml.ort_session import ort_session

    a = T.flatten(DUMPS)
    platt = np.array([[1.5, -0.2], [0.7, 0.1]])
    raw, p = ort_session(T.to_onnx(a, 4, 2, platt).SerializeToString()).run(None, {"x": X})
    want = T.predict(a, X, 2)
    assert raw == pytest.approx(want, abs=1e-6)
    assert p == pytest.approx(1 / (1 + np.exp(-(want * platt[:, 0] + platt[:, 1]))), abs=1e-6)


def test_single_precision_thresholds_never_move_a_record_to_the_other_side():
    rng = np.random.default_rng(0)
    x = rng.normal(size=2000).astype(np.float32)
    t = (x[:-1].astype(np.float64) + x[1:]) / 2
    t = np.concatenate([t, x.astype(np.float64), np.nextafter(x.astype(np.float64), -np.inf), [1.7976931348623157e308]])
    f = T.floor32(t)
    for v in x[:50]:
        assert ((float(v) <= t) == (v <= f)).all()


def test_what_the_export_cannot_represent_is_refused():
    deep = leaf(0.0, 1)
    for k in range(T.MAX_DEPTH + 1):
        deep = split(k, 0.0, deep, leaf(1.0, 1))
    for tree in (deep, {**split(0, 0, leaf(0, 1), leaf(1, 1)), "missing_type": "Zero"},
                 {**split(0, 0, leaf(0, 1), leaf(1, 1)), "decision_type": "=="}):
        with pytest.raises(ValueError):
            T.flatten([{"tree_info": [{"tree_structure": tree}]}])
