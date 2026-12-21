"""Tests for PandasGraph.reach_k, with the scipy and pandana engines."""

import numpy as np
import pandas as pd
import pytest

from pandasgraph import PandasGraph
from tests.test_aggregate import _random_graph
from tests.test_reach import GRAPHS


@pytest.fixture(params=list(GRAPHS))
def graph(request):
    return GRAPHS[request.param]()


def _one_way_chain() -> PandasGraph:
    """0 -> 1 -> 2 -> 3 -> 4, weights 1"""
    return PandasGraph(
        pd.Series([0, 1, 2, 3]),
        pd.Series([1, 2, 3, 4]),
        forward=pd.Series([True] * 4),
        backward=pd.Series([False] * 4),
        weights=pd.Series([1.0] * 4),
    )


def _reference(g, starts, k, limit=np.inf, direction="to") -> pd.DataFrame:
    """Brute force: isochrones from every node, then the k lowest start cost
    plus distance of each (group, node), ties by start id"""
    grouped = isinstance(starts.index, pd.MultiIndex)
    nodes = g.nodes.to_numpy()
    dist = g.isochrones(nodes).rename("d").reset_index()
    at_start, node_col = ("node", "start") if direction == "from" else ("start", "node")
    rows = []
    for key, cost in starts.items():
        group, start = key if grouped else (None, key)
        reach = dist.loc[dist[at_start] == start]
        for node, d in zip(reach[node_col], reach["d"], strict=True):
            if cost + d <= limit:
                rows.append((group, node, start, cost + d))
    df = pd.DataFrame(rows, columns=["group", "node", "start", "cost"])
    # a start repeated in a group keeps its lowest cost
    df = df.groupby(["group", "node", "start"], dropna=False, as_index=False)[
        "cost"
    ].min()
    df = df.sort_values(["group", "node", "cost", "start"])
    df["rank"] = df.groupby(["group", "node"], dropna=False).cumcount() + 1
    return df.loc[df["rank"] <= k]


def _assert_matches(res: pd.DataFrame, ref: pd.DataFrame, grouped: bool):
    levels = (["group"] if grouped else []) + ["node", "rank"]
    got = res.reset_index()
    got.columns = levels + ["start", "cost"]
    got = got.set_index(levels).sort_index()
    expected = ref.set_index(levels)[["start", "cost"]].sort_index()
    pd.testing.assert_index_equal(got.index, expected.index)
    np.testing.assert_array_equal(got["start"], expected["start"])
    np.testing.assert_allclose(got["cost"], expected["cost"], rtol=1e-12)


# -------------------------------------------------------------------------------------
# Semantics


@pytest.mark.parametrize("engine", ["scipy", "pandana"])
def test_one_way_chain(engine):
    if engine == "pandana":
        pytest.importorskip("pandana")
    g = _one_way_chain()
    starts = pd.Series(0.0, index=[2, 4])

    nearest = g.reach_k(starts, limit=2, direction="from", engine=engine)
    assert nearest["start"].to_dict() == {
        (0, 1): 2,
        (1, 1): 2,
        (2, 1): 2,
        (3, 1): 4,
        (4, 1): 4,
    }
    assert nearest["cost"].to_dict()[(0, 1)] == 2.0

    two = g.reach_k(starts, k=2, limit=2, direction="from", engine=engine)
    assert two.loc[(2, 2)].to_dict() == {"start": 4, "cost": 2.0}
    assert len(two) == 6

    # from the starts: 3 is reached from 2 only
    forward = g.reach_k(starts, k=2, limit=2, engine=engine)
    assert forward.loc[3]["start"].tolist() == [2]


def test_index_and_columns():
    g = _one_way_chain()
    starts = pd.Series(
        [0.0, 0.0],
        index=pd.MultiIndex.from_arrays([["a", "b"], [2, 4]], names=["type", "id"]),
    )
    res = g.reach_k(starts, limit=1, direction="from")
    assert res.index.names == ["type", "id", "rank"]
    assert list(res.columns) == ["start", "cost"]
    assert res["start"].dtype == np.int64
    assert res.index.get_level_values("type").tolist() == ["a", "a", "b", "b"]


def test_start_costs_limit_and_duplicates():
    g = _one_way_chain()
    starts = pd.Series([3.0, 1.0, 9.0], index=[2, 2, 0])
    res = g.reach_k(starts, k=2, limit=3, direction="from")
    # start 2 keeps cost 1, start 0 is above limit
    assert res["start"].unique().tolist() == [2]
    assert res["cost"].to_dict() == {(0, 1): 3.0, (1, 1): 2.0, (2, 1): 1.0}


@pytest.mark.parametrize("chunk_size", [1, 2, 10])
def test_ties_by_start_id(chunk_size):
    # 5 is at 1 from 30, 10 and 20, starts given in a shuffled order
    g = PandasGraph(
        pd.Series([10, 20, 30, 5]),
        pd.Series([5, 5, 5, 40]),
        weights=pd.Series([1.0, 1.0, 1.0, 1.0]),
    )
    starts = pd.Series(0.0, index=[30, 10, 20])
    res = g.reach_k(starts, k=2, limit=2, chunk_size=chunk_size)
    assert res.loc[5]["start"].tolist() == [10, 20]
    assert res.loc[40]["start"].tolist() == [10, 20]
    assert res.loc[40]["cost"].tolist() == [2.0, 2.0]


def test_empty_starts():
    g = _one_way_chain()
    res = g.reach_k(pd.Series([], dtype=float), k=2)
    assert len(res) == 0
    assert res.index.names == ["node", "rank"]


@pytest.mark.parametrize("k", [0, -1, 1.5, True])
def test_invalid_k(k):
    with pytest.raises(ValueError, match="k must"):
        _one_way_chain().reach_k(pd.Series(0.0, index=[0]), k=k)


def test_invalid_engine():
    with pytest.raises(ValueError, match="engine"):
        _one_way_chain().reach_k(pd.Series(0.0, index=[0]), engine="networkx")


# -------------------------------------------------------------------------------------
# Against the brute force reference


@pytest.mark.parametrize("k", [1, 3])
@pytest.mark.parametrize("direction", ["to", "from"])
@pytest.mark.parametrize("limit", [np.inf, 12.5])
def test_matches_reference(graph, k, direction, limit):
    starts = pd.Series(
        [0.0, 2.0, 1.0, 0.0, 3.0, 0.5],
        index=pd.MultiIndex.from_arrays(
            [["a", "a", "a", "b", "b", "b"], [0, 240, 480, 130, 60, 0]]
        ),
    )
    res = graph.reach_k(starts, k=k, limit=limit, direction=direction)
    ref = _reference(graph, starts, k, limit, direction)
    _assert_matches(res, ref, grouped=True)


def test_without_groups(graph):
    starts = pd.Series([0.0, 1.0, 0.0], index=[0, 240, 480])
    res = graph.reach_k(starts, k=2, limit=20, direction="from")
    _assert_matches(res, _reference(graph, starts, 2, 20, "from"), grouped=False)


def test_k1_costs_are_reach(graph):
    starts = pd.Series([0.0, 2.0, 1.0], index=[0, 240, 480])
    res = graph.reach_k(starts, limit=15, direction="from")
    reach = graph.reach(starts, limit=15, direction="from")
    np.testing.assert_allclose(
        res["cost"].droplevel("rank").sort_index(), reach.sort_index()
    )


def test_chunk_size(graph):
    starts = pd.Series([0.0, 2.0, 1.0, 0.5], index=[0, 240, 480, 130])
    pd.testing.assert_frame_equal(
        graph.reach_k(starts, k=3, limit=20, chunk_size=1),
        graph.reach_k(starts, k=3, limit=20, chunk_size=100),
    )


# -------------------------------------------------------------------------------------
# pandana engine


@pytest.mark.parametrize("k", [1, 3])
@pytest.mark.parametrize("direction", ["to", "from"])
def test_pandana_matches_scipy(k, direction):
    pytest.importorskip("pandana")
    # integer weights: pandana does not truncate them, but ties are frequent,
    # so only costs are compared
    g = _random_graph()
    assert g.multigraph
    rng = np.random.default_rng(4)
    nodes = rng.choice(g.nodes.to_numpy(), 12, replace=False)
    starts = pd.Series(
        0.0, index=pd.MultiIndex.from_arrays([np.repeat(["a", "b"], 6), nodes])
    )
    expected = g.reach_k(starts, k=k, limit=7, direction=direction)
    res = g.reach_k(starts, k=k, limit=7, direction=direction, engine="pandana")
    pd.testing.assert_index_equal(res.index, expected.index)
    np.testing.assert_allclose(res["cost"], expected["cost"], rtol=1e-6)


def test_pandana_needs_limit_and_zero_costs():
    pytest.importorskip("pandana")
    g = _one_way_chain()
    with pytest.raises(ValueError, match="finite limit"):
        g.reach_k(pd.Series(0.0, index=[2]), engine="pandana")
    with pytest.raises(ValueError, match="start costs"):
        g.reach_k(pd.Series(1.0, index=[2]), limit=3, engine="pandana")
