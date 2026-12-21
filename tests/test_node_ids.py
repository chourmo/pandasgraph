"""Node ids of any type: text, large or negative integers give the same
results as small integers, once mapped back."""

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from pandasgraph import PandasGraph

# -------------------------------------------------------------------------------------
# Graphs with the same structure and other ids


def _grid_edges(directed: bool, parallel: bool, seed: int = 0) -> dict:
    """Weighted 7 x 7 grid with ids 0 to 48, as in test_reach._grid"""
    rng = np.random.default_rng(seed)
    k = 7
    ids = np.arange(k * k).reshape(k, k)
    s = np.r_[ids[:, :-1].ravel(), ids[:-1, :].ravel()]
    t = np.r_[ids[:, 1:].ravel(), ids[1:, :].ravel()]
    if parallel:
        extra = rng.choice(len(s), 15, replace=False)
        flip = rng.random(15) < 0.5
        s, t = (
            np.r_[s, np.where(flip, t[extra], s[extra])],
            np.r_[t, np.where(flip, s[extra], t[extra])],
        )
    edges = {"sources": s, "targets": t, "weights": rng.uniform(1, 10, len(s))}
    if directed:
        forward = rng.random(len(s)) < 0.85
        edges["forward"] = forward
        edges["backward"] = ~forward | (rng.random(len(s)) < 0.6)
        edges["reverse_weights"] = rng.uniform(1, 10, len(s))
    return edges


IDS = {
    "text": lambda i: pd.Series([f"n{x}" for x in i], dtype="str"),
    "pyarrow_text": lambda i: pd.Series([f"n{x}" for x in i], dtype="string[pyarrow]"),
    "large": lambda i: pd.Series(np.asarray(i, dtype=np.int64) * 10**12 + 7),
    "negative": lambda i: pd.Series(-np.asarray(i, dtype=np.int64) - 1),
}
GRIDS = {
    "undirected": (False, False),
    "directed": (True, False),
    "undirected_multi": (False, True),
    "directed_multi": (True, True),
}


def _build(edges: dict, to_id=None) -> PandasGraph:
    kwargs = {k: pd.Series(v) for k, v in edges.items()}
    if to_id is not None:
        kwargs["sources"] = to_id(edges["sources"])
        kwargs["targets"] = to_id(edges["targets"])
    return PandasGraph(**kwargs)


@pytest.fixture(params=list(GRIDS))
def grid(request):
    return _grid_edges(*GRIDS[request.param])


@pytest.fixture(params=list(IDS))
def to_id(request):
    return IDS[request.param]


class _Back:
    """Map the other ids back to the integer ids"""

    def __init__(self, to_id):
        ids = to_id(np.arange(49))
        self.map = dict(zip(ids.tolist(), range(49), strict=True))

    def __call__(self, values):
        return [self.map[v] for v in values]

    def index(self, index: pd.Index) -> pd.Index:
        """An index with its node levels mapped back"""
        if not isinstance(index, pd.MultiIndex):
            return pd.Index(self(index), name=index.name)
        levels = [
            self(index.get_level_values(i))
            if name in NODE_LEVELS
            else index.get_level_values(i)
            for i, name in enumerate(index.names)
        ]
        return pd.MultiIndex.from_arrays(levels, names=index.names)


NODE_LEVELS = ("node", "source", "target", "start")


def _same(res, ref, back: _Back):
    """res, with ids mapped back, equals ref, rows in any order"""
    res = res.copy()
    res.index = back.index(res.index)
    if isinstance(res, pd.DataFrame) and "start" in res.columns:
        res["start"] = back(res["start"])
    res = res.sort_index()
    ref = ref.sort_index()
    if isinstance(ref, pd.Series):
        pd.testing.assert_series_equal(res, ref, check_index_type=False)
    else:
        pd.testing.assert_frame_equal(res, ref, check_index_type=False)


# -------------------------------------------------------------------------------------
# Same results as with integer ids


def test_nodes_degrees_edges(grid, to_id):
    ref, g, back = _build(grid), _build(grid, to_id), _Back(to_id)
    assert back(g.nodes) == ref.nodes.tolist()
    _same(g.degree(), ref.degree(), back)
    _same(g.components(), ref.components(), back)
    edges = g.edges()
    pairs = sorted(zip(back(edges["source"]), back(edges["target"]), strict=True))
    ref_edges = ref.edges()
    assert pairs == sorted(zip(ref_edges["source"], ref_edges["target"], strict=True))


def test_shortest_paths(grid, to_id):
    ref, g, back = _build(grid), _build(grid, to_id), _Back(to_id)
    pairs = [(0, 48), (3, 45), (10, 10), (20, 6)]
    ref_pairs = pd.MultiIndex.from_tuples(pairs)
    other = to_id([p for pair in pairs for p in pair]).tolist()
    g_pairs = pd.MultiIndex.from_arrays([other[::2], other[1::2]])
    limits = [30.0, 30.0, 0.0, 15.0]

    dist = g.shortest_distances(g_pairs)["cost"].to_numpy()
    np.testing.assert_allclose(dist, ref.shortest_distances(ref_pairs)["cost"])
    paths = g.shortest_paths(g_pairs, limit=pd.Series(limits, index=g_pairs))
    ref_paths = ref.shortest_paths(ref_pairs, limit=pd.Series(limits, index=ref_pairs))
    assert len(paths) == len(ref_paths) > 0
    assert [back(p) for p in paths["path"].tolist()] == ref_paths["path"].tolist()
    assert paths["path"].dtype == pd.ArrowDtype(pa.list_(g._id_type))


def test_isochrones(grid, to_id):
    ref, g, back = _build(grid), _build(grid, to_id), _Back(to_id)
    starts = [0, 24]
    limits = [15.0, 8.0]
    ids = pd.Index(to_id(starts))
    res = g.isochrones(ids, limit=pd.Series(limits, index=ids))
    ref_res = ref.isochrones(starts, limit=pd.Series(limits, index=starts))
    _same(res, ref_res, back)


@pytest.mark.parametrize("direction", ["to", "from"])
def test_reach(grid, to_id, direction):
    ref, g, back = _build(grid), _build(grid, to_id), _Back(to_id)
    groups, nodes, costs = ["a", "a", "b"], [0, 48, 24], [0.0, 2.0, 1.0]
    ref_starts = pd.Series(
        costs, index=pd.MultiIndex.from_arrays([groups, nodes], names=["g", "node"])
    )
    starts = pd.Series(
        costs,
        index=pd.MultiIndex.from_arrays([groups, to_id(nodes)], names=["g", "node"]),
    )
    res = g.reach(starts, limit=20, direction=direction)
    _same(res, ref.reach(ref_starts, limit=20, direction=direction), back)

    table = g.reach_table(to_id(nodes), limit=20, direction=direction)
    ref_table = ref.reach_table(nodes, limit=20, direction=direction)
    _same(table.combine(starts), ref_table.combine(ref_starts), back)


@pytest.mark.parametrize("k", [1, 2])
def test_reach_k(grid, to_id, k):
    ref, g, back = _build(grid), _build(grid, to_id), _Back(to_id)
    nodes = [0, 48, 24, 7]
    res = g.reach_k(pd.Series(0.0, index=to_id(nodes)), k=k, limit=20, direction="from")
    ref_res = ref.reach_k(pd.Series(0.0, index=nodes), k=k, limit=20, direction="from")
    # ties are ranked by start id, whose order differs: compare the costs
    _same(res["cost"], ref_res["cost"], back)


def test_aggregate(grid, to_id):
    ref, g, back = _build(grid), _build(grid, to_id), _Back(to_id)
    nodes = [0, 48, 24, 24]
    values = pd.Series([1.0, 2.0, 3.0, 4.0])
    res = g.aggregate(values.set_axis(to_id(nodes)), [5, 15])
    _same(res, ref.aggregate(values.set_axis(nodes), [5, 15]), back)


# -------------------------------------------------------------------------------------
# Lookup


def test_large_ids_have_no_dense_map():
    g = PandasGraph(pd.Series([0, 10**15]), pd.Series([1, 2]))
    assert g._internal_map is None
    assert g.to_internal([10**15, 2]).tolist() == [1, 3]


def test_small_ids_have_a_dense_map():
    g = PandasGraph(pd.Series([0, 100]), pd.Series([1, 2]))
    assert g._internal_map is not None
    assert g.to_internal([100, 2]).tolist() == [1, 3]


def test_unknown_text_ids():
    g = PandasGraph(pd.Series(["a", "b"]), pd.Series(["b", "c"]))
    with pytest.raises(ValueError, match=r"not in graph: \['z'\]"):
        g.to_internal(["a", "z"])
    with pytest.raises(ValueError, match="not in graph"):
        g.to_internal([1])


def test_text_multigraph_edges_and_paths():
    g = PandasGraph(
        pd.Series(["a", "a", "b"]),
        pd.Series(["b", "b", "c"]),
        weights=pd.Series([3.0, 1.0, 1.0]),
    )
    assert g.multigraph
    assert g.nodes.tolist() == ["a", "b", "c"]
    assert sorted(map(tuple, g.edges().to_numpy().tolist())) == [
        ("a", "b"),
        ("a", "b"),
        ("b", "c"),
    ]
    pairs = pd.MultiIndex.from_tuples([("a", "c")])
    paths = g.shortest_paths(pairs)
    assert paths["path"].tolist() == [["a", "b", "c"]]
    assert paths["cost"].tolist() == [2.0]
