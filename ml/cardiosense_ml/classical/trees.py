"""Boosted trees as plain arrays: export to ONNX, and exact Shapley contributions with numpy only.

Why our own contributions. The server needs "which measurements pushed this up", and the usual ways bring a large
dependency along: shap pulls in numba and a compiler, LightGBM's pred_contrib needs LightGBM and OpenMP on the
server. The trees here are at most 5 decisions deep, and for a tree that shallow the path-dependent TreeSHAP values
(Lundberg et al. 2020, the ones LightGBM's pred_contrib gives) have a closed form per leaf that numpy evaluates for
every leaf at once, in a few milliseconds. Tests check it three ways: against the definition (every coalition
enumerated), against LightGBM's own contributions, and that they add up to the ONNX model's output.

Closed form. A leaf with value v is reached through decisions on distinct measurements 1..D. For measurement i let o_i be 1
if x goes the leaf's way at every decision on i and else 0, and z_i the share of training records that went that way. If
only the measurements in S are known, the leaf contributes v * prod_{S} o * prod_{not S} z, so the Shapley value of i is
  v * (o_i - z_i) * sum_k k! (D-1-k)! / D! * [t^k] prod_{j != i} (z_j + o_j t).
Unused places (shorter paths) are filled with o = z = 1: such a place changes nothing and gets zero.
"""
from __future__ import annotations

import math

import numpy as np

MAX_DEPTH = 5


def floor32(x) -> np.ndarray:
    """The largest float32 not above x. For float32 inputs "value <= x" and "value <= floor32(x)" are the same test, so
    the single-precision thresholds ONNX stores take exactly the same turns as LightGBM's double-precision ones."""
    x = np.asarray(x, np.float64)
    with np.errstate(over="ignore"):  # LightGBM writes 1.8e308 for "everything that was measured": stays the largest float32
        f = x.astype(np.float32)
    return np.where(f.astype(np.float64) > x, np.nextafter(f, np.float32(-np.inf)), f).astype(np.float32)


def flatten(dumps: list[dict]) -> dict[str, np.ndarray]:
    """dumps: one LightGBM dump_model() per finding. Returns node and leaf arrays for all of them.

    Nodes: feature, threshold (float32), nan_left (where a missing value goes), left, right (child node index, or
    -1 - leaf index), finding. Leaves: value, finding, and the path as [leaf, MAX_DEPTH] arrays: path_node (-1: unused),
    path_left, path_slot, slot_feature (-1: unused), slot_zero."""
    nodes: list[tuple] = []
    leaves: list[dict] = []
    roots: list[tuple[int, int]] = []  # (finding, node index or -1 - leaf index)

    def walk(t: dict, k: int, path: list[tuple]) -> int:
        if "leaf_value" in t:
            if len(path) > MAX_DEPTH:
                raise ValueError(f"a tree is deeper than {MAX_DEPTH}")
            slots: dict[int, int] = {}
            zero = np.ones(MAX_DEPTH)
            row = {"value": float(t["leaf_value"]), "finding": k, "node": [-1] * MAX_DEPTH, "left": [False] * MAX_DEPTH,
                   "slot": [0] * MAX_DEPTH}
            for d, (node, left, feature, share) in enumerate(path):
                s = slots.setdefault(feature, len(slots))
                zero[s] *= share
                row["node"][d], row["left"][d], row["slot"][d] = node, left, s
            row["slot_feature"] = [*slots, *([-1] * (MAX_DEPTH - len(slots)))]
            row["slot_zero"] = zero
            leaves.append(row)
            return -len(leaves)
        if t["decision_type"] != "<=":
            raise ValueError(f"unsupported decision {t['decision_type']!r}")
        if t["missing_type"] == "Zero":
            raise ValueError("zero_as_missing models are not supported")
        # LightGBM: a missing value goes the learned way if the measurement was ever missing in training, else counts as 0
        nan_left = bool(t["default_left"]) if t["missing_type"] == "NaN" else bool(0.0 <= t["threshold"])
        me = len(nodes)
        nodes.append(None)
        n = float(t["internal_count"])
        count = lambda c: float(c.get("leaf_count", c.get("internal_count")))
        f = int(t["split_feature"])
        left = walk(t["left_child"], k, [*path, (me, True, f, count(t["left_child"]) / n)])
        right = walk(t["right_child"], k, [*path, (me, False, f, count(t["right_child"]) / n)])
        nodes[me] = (f, float(t["threshold"]), nan_left, left, right, k)
        return me

    for k, dump in enumerate(dumps):
        for tree in dump["tree_info"]:
            roots.append((k, walk(tree["tree_structure"], k, [])))
    cols = list(zip(*nodes)) if nodes else [[]] * 6
    return {
        "feature": np.array(cols[0], np.int32), "threshold": floor32(np.array(cols[1], np.float64)),
        "nan_left": np.array(cols[2], bool), "left": np.array(cols[3], np.int32), "right": np.array(cols[4], np.int32),
        "node_finding": np.array(cols[5], np.int16),
        "root": np.array([r for _, r in roots], np.int32), "root_finding": np.array([k for k, _ in roots], np.int16),
        "value": np.array([l["value"] for l in leaves], np.float64),
        "leaf_finding": np.array([l["finding"] for l in leaves], np.int16),
        "path_node": np.array([l["node"] for l in leaves], np.int32).reshape(-1, MAX_DEPTH),
        "path_left": np.array([l["left"] for l in leaves], bool).reshape(-1, MAX_DEPTH),
        "path_slot": np.array([l["slot"] for l in leaves], np.int8).reshape(-1, MAX_DEPTH),
        "slot_feature": np.array([l["slot_feature"] for l in leaves], np.int32).reshape(-1, MAX_DEPTH),
        "slot_zero": np.array([l["slot_zero"] for l in leaves], np.float64).reshape(-1, MAX_DEPTH),
    }


class Explainer:
    """Contributions of every measurement to one finding's raw output (explain) or to all of them (calling it)."""

    def __init__(self, arrays: dict[str, np.ndarray], n_features: int, n_findings: int):
        self.a = a = {k: np.asarray(v) for k, v in arrays.items()}
        self.n_features, self.n_findings = n_features, n_findings
        D = MAX_DEPTH
        self.w = np.array([math.factorial(k) * math.factorial(D - 1 - k) / math.factorial(D) for k in range(D)])
        self.bias = np.bincount(a["leaf_finding"], weights=a["value"] * a["slot_zero"].prod(axis=1), minlength=n_findings)
        if (np.diff(a["leaf_finding"]) < 0).any():
            raise ValueError("leaves must be stored finding by finding")
        self.parts = []
        for k in range(n_findings):
            lo, hi = np.searchsorted(a["leaf_finding"], [k, k + 1])
            node, used = a["path_node"][lo:hi], a["path_node"][lo:hi] >= 0
            slot_used = a["slot_feature"][lo:hi] >= 0
            self.parts.append({
                "value": a["value"][lo:hi], "zero": a["slot_zero"][lo:hi].T.copy(), "node": node[used],
                "left": a["path_left"][lo:hi][used], "slot": np.nonzero(used)[0] * D + a["path_slot"][lo:hi][used],
                "slot_used": slot_used, "feature": a["slot_feature"][lo:hi][slot_used]})

    def turns(self, x: np.ndarray) -> np.ndarray:
        """Which way x goes at every decision of every tree (True: left)."""
        v = np.asarray(x, np.float32)[self.a["feature"]]
        with np.errstate(invalid="ignore"):
            return np.where(np.isnan(v), self.a["nan_left"], v <= self.a["threshold"])

    def explain(self, turns: np.ndarray, k: int) -> np.ndarray:
        """[features] contributions to finding k, given turns(x). With bias[k] they add up to its raw output."""
        p, D = self.parts[k], MAX_DEPTH
        one = np.ones(len(p["value"]) * D)
        one[p["slot"][turns[p["node"]] != p["left"]]] = 0.0
        one, zero = one.reshape(-1, D).T, p["zero"]  # [place, leaf]
        phi = np.empty_like(one)
        for i in range(D):
            coef = [np.ones(one.shape[1])]
            for j in range(D):
                if j == i:
                    continue
                nxt = [zero[j] * coef[0]]
                nxt += [zero[j] * coef[c] + one[j] * coef[c - 1] for c in range(1, len(coef))]
                nxt.append(one[j] * coef[-1])
                coef = nxt
            phi[i] = p["value"] * (one[i] - zero[i]) * sum(w * c for w, c in zip(self.w, coef))
        return np.bincount(p["feature"], weights=phi.T[p["slot_used"]], minlength=self.n_features)

    def __call__(self, x: np.ndarray) -> np.ndarray:
        """x: [features] float32 (NaN: not measured). Returns [findings, features]; with self.bias the rows add up to
        the raw outputs."""
        t = self.turns(x)
        return np.stack([self.explain(t, k) for k in range(self.n_findings)])


def predict(arrays: dict[str, np.ndarray], X: np.ndarray, n_findings: int) -> np.ndarray:
    """Raw outputs [records, findings] by walking the trees (reference for the ONNX export)."""
    X = np.asarray(X, np.float32)
    out = np.zeros((len(X), n_findings))
    rows = np.arange(len(X))
    for k, root in zip(arrays["root_finding"], arrays["root"]):
        at = np.full(len(X), root, np.int32)
        while (at >= 0).any():
            live = at >= 0
            n = at[live]
            v = X[rows[live], arrays["feature"][n]]
            with np.errstate(invalid="ignore"):
                left = np.where(np.isnan(v), arrays["nan_left"][n], v <= arrays["threshold"][n])
            at[live] = np.where(left, arrays["left"][n], arrays["right"][n])
        out[:, k] += arrays["value"][-1 - at]
    return out


def to_onnx(arrays: dict[str, np.ndarray], n_features: int, n_findings: int, platt: np.ndarray, producer: str = "cardiosense"):
    """One tree-ensemble node for all findings, then each finding's Platt scaling. Input "x" [n, features] float32 with NaN
    for what was not measured; outputs "raw" and "probability" [n, findings]. platt: [findings, 2] (slope, offset)."""
    from onnx import TensorProto, checker, helper, numpy_helper

    cols: dict[str, list] = {k: [] for k in ("treeids", "nodeids", "featureids", "modes", "values", "true", "false", "nan")}
    target: dict[str, list] = {k: [] for k in ("treeids", "nodeids", "ids", "weights")}

    def add(tree: int, ref: int, finding: int, counter: list[int]) -> int:
        me = counter[0]
        counter[0] += 1
        at = len(cols["treeids"])
        leaf = ref < 0
        for k, v in (("treeids", tree), ("nodeids", me), ("featureids", 0 if leaf else int(arrays["feature"][ref])),
                     ("modes", "LEAF" if leaf else "BRANCH_LEQ"),
                     ("values", 0.0 if leaf else float(arrays["threshold"][ref])), ("true", 0), ("false", 0),
                     ("nan", 0 if leaf else int(arrays["nan_left"][ref]))):
            cols[k].append(v)
        if leaf:
            target["treeids"].append(tree)
            target["nodeids"].append(me)
            target["ids"].append(finding)
            target["weights"].append(float(arrays["value"][-1 - ref]))
        else:
            cols["true"][at] = add(tree, int(arrays["left"][ref]), finding, counter)
            cols["false"][at] = add(tree, int(arrays["right"][ref]), finding, counter)
        return me

    for tree, (k, root) in enumerate(zip(arrays["root_finding"], arrays["root"])):
        add(tree, int(root), int(k), [0])
    trees = helper.make_node(
        "TreeEnsembleRegressor", ["x"], ["raw"], domain="ai.onnx.ml", n_targets=n_findings, aggregate_function="SUM",
        post_transform="NONE", nodes_treeids=cols["treeids"], nodes_nodeids=cols["nodeids"],
        nodes_featureids=cols["featureids"], nodes_modes=cols["modes"], nodes_values=cols["values"],
        nodes_truenodeids=cols["true"], nodes_falsenodeids=cols["false"],
        nodes_missing_value_tracks_true=cols["nan"], target_treeids=target["treeids"], target_nodeids=target["nodeids"],
        target_ids=target["ids"], target_weights=target["weights"])
    platt = np.asarray(platt, np.float32)
    graph = helper.make_graph(
        [trees, helper.make_node("Mul", ["raw", "slope"], ["scaled"]), helper.make_node("Add", ["scaled", "offset"], ["z"]),
         helper.make_node("Sigmoid", ["z"], ["probability"])], "classical_reader",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["n", n_features])],
        [helper.make_tensor_value_info("raw", TensorProto.FLOAT, ["n", n_findings]),
         helper.make_tensor_value_info("probability", TensorProto.FLOAT, ["n", n_findings])],
        [numpy_helper.from_array(platt[:, 0], "slope"), numpy_helper.from_array(platt[:, 1], "offset")])
    model = helper.make_model(graph, producer_name=producer, ir_version=8,
                              opset_imports=[helper.make_opsetid("", 17), helper.make_opsetid("ai.onnx.ml", 3)])
    checker.check_model(model)
    return model
