"""Tests for PandasGraph.reach, ReachTable and finite weights."""

import numpy as np
import pandas as pd
import pytest

from pandasgraph import PandasGraph, ReachTable

# -------------------------------------------------------------------------------------
# Graphs


def _grid(directed: bool, parallel: bool, seed: int = 0) -> PandasGraph:
    """Weighted 7 x 7 grid with sparse node ids (multiples of 10).

    directed: one-way edges and different reverse weights.
    parallel: duplicated edges, in both orientations, with other weights."""
    rng = np.random.default_rng(seed)
    k = 7
    ids = np.arange(k * k).reshape(k, k) * 10
    s = np.r_[ids[:, :-1].ravel(), ids[:-1, :].ravel()]
    t = np.r_[ids[:, 1:].ravel(), ids[1:, :].ravel()]
    if parallel:
        extra = rng.choice(len(s), 15, replace=False)
        flip = rng.random(15) < 0.5
        s, t = (
            np.r_[s, np.where(flip, t[extra], s[extra])],
            np.r_[t, np.where(flip, s[extra], t[extra])],
        )
    w = rng.uniform(1, 10, len(s))
    if not directed:
        return PandasGraph(pd.Series(s), pd.Series(t), weights=pd.Series(w))

    forward = rng.random(len(s)) < 0.85
    backward = ~forward | (rng.random(len(s)) < 0.6)
    return PandasGraph(
        pd.Series(s),
        pd.Series(t),
        forward=pd.Series(forward),
        backward=pd.Series(backward),
        weights=pd.Series(w),
        reverse_weights=pd.Series(rng.uniform(1, 10, len(s))),
    )


GRAPHS = {
    "undirected": lambda: _grid(directed=False, parallel=False),
    "directed": lambda: _grid(directed=True, parallel=False),
    "undirected_multi": lambda: _grid(directed=False, parallel=True),
    "directed_multi": lambda: _grid(directed=True, parallel=True),
}


@pytest.fixture(params=list(GRAPHS))
def graph(request):
    return GRAPHS[request.param]()


def _reference(g: PandasGraph, starts: pd.Series, limit: float = np.inf) -> pd.Series:
    """Brute force: one isochrone per start, plus its cost, lowest per node"""
    grouped = isinstance(starts.index, pd.MultiIndex)
    rows = []
    for key, cost in starts.items():
        group, node = key if grouped else (None, key)
        dist = g.isochrones([node])
        for (_, target), d in dist.items():
            if cost + d <= limit:
                rows.append((group, target, cost + d))
    df = pd.DataFrame(rows, columns=["group", "node", "cost"])
    best = df.groupby(["group", "node"], sort=False, dropna=False)["cost"].min()
    return {(k if grouped else k[1]): v for k, v in best.items()}


def _assert_same(res: pd.Series, ref: dict, rtol: float = 1e-12):
    assert set(res.index) == set(ref)
    values = np.array([ref[k] for k in res.index])
    assert np.allclose(res.to_numpy(), values, rtol=rtol, atol=0)


def _grouped(entries: list[tuple]) -> pd.Series:
    """Series of start costs from (group, node, cost) tuples"""
    groups, nodes, costs = zip(*entries, strict=True)
    return pd.Series(
        costs, index=pd.MultiIndex.from_arrays([groups, nodes], names=["g", "n"])
    )


def _reference_reverse(
    g: PandasGraph, starts: pd.Series, limit: float = np.inf
) -> dict:
    """Brute force: isochrones from every node, then the lowest start cost plus
    the distance from the node to the start"""
    grouped = isinstance(starts.index, pd.MultiIndex)
    nodes = g.nodes.to_numpy()
    dist = g.isochrones(nodes).rename("d").reset_index()
    rows = []
    for key, cost in starts.items():
        group, node = key if grouped else (None, key)
        to_start = dist.loc[dist["node"] == node]
        for source, d in zip(to_start["start"], to_start["d"], strict=True):
            if cost + d <= limit:
                rows.append((group, source, cost + d))
    df = pd.DataFrame(rows, columns=["group", "node", "cost"])
    best = df.groupby(["group", "node"], sort=False, dropna=False)["cost"].min()
    return {(k if grouped else k[1]): v for k, v in best.items()}


# -------------------------------------------------------------------------------------
# reach


class TestReach:
    def test_one_start_is_isochrone(self, graph):
        res = graph.reach(pd.Series([0.0], index=[240]))
        iso = graph.isochrones([240])
        _assert_same(res, {t: d for (_, t), d in iso.items()})

    @pytest.mark.parametrize("limit", [np.inf, 12.0])
    def test_several_starts(self, graph, limit):
        starts = pd.Series([0.0, 3.5, 1.0, 7.0], index=[0, 240, 480, 130])
        res = graph.reach(starts, limit=None if np.isinf(limit) else limit)
        _assert_same(res, _reference(graph, starts, limit))

    @pytest.mark.parametrize("limit", [np.inf, 15.0])
    def test_groups(self, graph, limit):
        starts = _grouped(
            [
                ("b", 0, 2.0),
                ("b", 480, 0.0),
                ("a", 240, 5.0),
                ("c", 130, 0.0),
                ("a", 60, 1.5),
            ]
        )
        res = graph.reach(starts, limit=None if np.isinf(limit) else limit)
        _assert_same(res, _reference(graph, starts, limit))
        assert res.index.names == ["g", "n"]
        # groups in order of first appearance, nodes sorted in each group
        groups = res.index.get_level_values(0)
        assert list(pd.unique(groups)) == ["b", "a", "c"]
        for group in ("a", "b", "c"):
            assert res.loc[group].index.is_monotonic_increasing

    @pytest.mark.parametrize("chunk_size", [1, 2, 3, 100])
    def test_chunks(self, graph, chunk_size):
        starts = _grouped(
            [(g, n, c) for g in range(5) for n, c in ((g * 50, 1.0), (300, g * 2.0))]
        )
        ref = graph.reach(starts, limit=20)
        res = graph.reach(starts, limit=20, chunk_size=chunk_size)
        pd.testing.assert_series_equal(res, ref)

    def test_duplicated_start_keeps_lowest_cost(self, graph):
        starts = pd.Series([4.0, 1.0, 9.0], index=[240, 240, 240])
        res = graph.reach(starts)
        ref = graph.reach(pd.Series([1.0], index=[240]))
        pd.testing.assert_series_equal(res, ref)

    def test_zero_cost_and_start_included(self, graph):
        res = graph.reach(pd.Series([0.0, 2.0], index=[0, 480]), limit=5)
        assert res.loc[0] == 0.0
        assert res.loc[480] == 2.0

    def test_start_above_limit(self):
        g = _grid(directed=False, parallel=False)
        res = g.reach(pd.Series([6.0, 0.0], index=[0, 480]), limit=5)
        assert 0 not in res.index
        assert res.loc[480] == 0.0

    def test_index_name_and_dtype(self):
        g = _grid(directed=False, parallel=False)
        res = g.reach(pd.Series([0.0], index=pd.Index([0], name="stop")))
        assert res.index.name == "stop"
        assert res.name == "cost"
        assert res.dtype == np.float64
        res = g.reach(pd.Series([0.0], index=[0]))
        assert res.index.name == "node"

    def test_multigraph_excludes_dummies(self):
        g = PandasGraph(
            pd.Series([0, 0, 1]),
            pd.Series([1, 1, 2]),
            weights=pd.Series([2.0, 1.0, 1.0]),
        )
        res = g.reach(pd.Series([0.0], index=[0]))
        assert res.to_dict() == {0: 0.0, 1: 1.0, 2: 2.0}

    def test_undirected_reverse_parallel_edges(self):
        """Edges a-b and b-a: the cheapest is used in both directions."""
        g = PandasGraph(
            pd.Series([0, 1]), pd.Series([1, 0]), weights=pd.Series([5.0, 2.0])
        )
        assert g.reach(pd.Series([0.0], index=[0])).to_dict() == {0: 0.0, 1: 2.0}
        assert g.reach(pd.Series([0.0], index=[1])).to_dict() == {0: 2.0, 1: 0.0}

    def test_zero_weights(self):
        g = PandasGraph(
            pd.Series([0, 1]), pd.Series([1, 2]), weights=pd.Series([0.0, 0.0])
        )
        res = g.reach(pd.Series([1.5], index=[2]))
        assert res.to_dict() == {0: 1.5, 1: 1.5, 2: 1.5}

    def test_unweighted(self):
        g = PandasGraph(pd.Series([0, 1, 2]), pd.Series([1, 2, 3]))
        res = g.reach(pd.Series([0.0, 0.0], index=[0, 3]))
        assert res.to_dict() == {0: 0.0, 1: 1.0, 2: 1.0, 3: 0.0}

    def test_directed_one_way(self):
        g = PandasGraph(
            pd.Series([0, 1]),
            pd.Series([1, 2]),
            forward=pd.Series([True, True]),
            backward=pd.Series([False, False]),
        )
        assert g.reach(pd.Series([0.0], index=[1])).to_dict() == {1: 0.0, 2: 1.0}

    def test_empty_starts(self):
        g = _grid(directed=False, parallel=False)
        res = g.reach(pd.Series([], dtype=float, index=pd.Index([], dtype=int)))
        assert len(res) == 0
        res = g.reach(_grouped([("a", 0, 0.0)]).iloc[:0])
        assert len(res) == 0
        assert res.index.names == ["g", "n"]

    def test_unknown_start(self):
        g = _grid(directed=False, parallel=False)
        with pytest.raises(ValueError, match="Nodes not in graph"):
            g.reach(pd.Series([0.0], index=[5]))

    @pytest.mark.parametrize("cost", [-1.0, np.nan, np.inf])
    def test_invalid_costs(self, cost):
        g = _grid(directed=False, parallel=False)
        with pytest.raises(ValueError, match="Start costs"):
            g.reach(pd.Series([0.0, cost], index=[0, 10]))

    def test_invalid_index(self):
        g = _grid(directed=False, parallel=False)
        idx = pd.MultiIndex.from_tuples([(0, 0, 0)])
        with pytest.raises(ValueError, match="starts index"):
            g.reach(pd.Series([0.0], index=idx))
        with pytest.raises(ValueError, match="Series"):
            g.reach([0])


class TestReachFrom:
    def test_directed_one_way(self):
        g = PandasGraph(
            pd.Series([0, 1]),
            pd.Series([1, 2]),
            forward=pd.Series([True, True]),
            backward=pd.Series([False, False]),
        )
        starts = pd.Series([0.0], index=[1])
        assert g.reach(starts, direction="from").to_dict() == {0: 1.0, 1: 0.0}

    @pytest.mark.parametrize("limit", [np.inf, 12.5])
    def test_groups(self, graph, limit):
        starts = _grouped(
            [("a", 0, 0.0), ("a", 240, 3.0), ("b", 480, 1.0), ("b", 130, 0.0)]
        )
        res = graph.reach(starts, limit=limit, direction="from")
        _assert_same(res, _reference_reverse(graph, starts, limit))

    @pytest.mark.parametrize("method", ["reach", "reach_table", "reach_k"])
    def test_invalid_direction(self, graph, method):
        with pytest.raises(ValueError, match="direction must be 'to' or 'from'"):
            if method == "reach_table":
                graph.reach_table([0], 10, direction="back")
            else:
                getattr(graph, method)(pd.Series([0.0], index=[0]), direction="back")

    def test_undirected_is_reach(self):
        g = GRAPHS["undirected_multi"]()
        starts = pd.Series([0.0, 2.0], index=[0, 240])
        pd.testing.assert_series_equal(
            g.reach(starts, direction="from"), g.reach(starts)
        )

    def test_table_combine_is_reach(self, graph):
        table = graph.reach_table([0, 240, 480], limit=20, direction="from")
        assert table.direction == "from"
        starts = _grouped([("a", 0, 1.0), ("a", 480, 0.0), ("b", 240, 2.0)])
        res = table.combine(starts, limit=15)
        ref = graph.reach(starts, limit=15, direction="from")
        pd.testing.assert_index_equal(res.index, ref.index)
        assert np.allclose(res, ref, rtol=1e-6, atol=0)


# -------------------------------------------------------------------------------------
# ReachTable


class TestReachTable:
    def test_combine_is_reach(self, graph):
        table = graph.reach_table([0, 240, 480, 130, 60], limit=20)
        starts = _grouped(
            [
                ("b", 0, 2.0),
                ("b", 480, 0.0),
                ("a", 240, 5.0),
                ("a", 60, 1.5),
                ("c", 130, 0.0),
                ("c", 0, 4.0),
            ]
        )
        for limit in (20, 12.5):
            res = table.combine(starts, limit=limit)
            ref = graph.reach(starts, limit=limit)
            pd.testing.assert_index_equal(res.index, ref.index)
            assert np.allclose(res, ref, rtol=1e-6, atol=0)

    def test_combine_without_groups(self, graph):
        table = graph.reach_table(pd.Index([0, 240]), limit=None)
        starts = pd.Series([1.0, 0.0], index=[0, 240])
        res = table.combine(starts)
        ref = graph.reach(starts)
        pd.testing.assert_index_equal(res.index, ref.index)
        assert np.allclose(res, ref, rtol=1e-6, atol=0)

    def test_cap(self, graph):
        """With a cap, each start reaches nodes within cap of it."""
        table = graph.reach_table([0, 480], limit=20)
        starts = pd.Series([3.0, 0.0], index=[0, 480])
        res = table.combine(starts, cap=8)
        ref = {}
        for start, cost in starts.items():
            iso = graph.isochrones([start], limit=8)
            for (_, node), d in iso.items():
                ref[node] = min(ref.get(node, np.inf), cost + d)
        _assert_same(res, ref, rtol=1e-6)

    def test_cap_above_limit(self, graph):
        table = graph.reach_table([0], limit=10)
        with pytest.raises(ValueError, match="cap"):
            table.combine(pd.Series([0.0], index=[0]), cap=11)

    def test_start_not_in_table(self, graph):
        table = graph.reach_table([0], limit=10)
        with pytest.raises(ValueError, match="Starts not in table: \\[240\\]"):
            table.combine(pd.Series([0.0, 1.0], index=[0, 240]))

    @pytest.mark.parametrize("chunk_size", [1, 2, None])
    def test_chunks_and_duplicates(self, graph, chunk_size):
        ref = graph.reach_table([0, 240, 480], limit=15)
        table = graph.reach_table([0, 240, 0, 480], limit=15, chunk_size=chunk_size)
        assert list(table.starts) == [0, 240, 480]
        pd.testing.assert_series_equal(table.to_series(), ref.to_series())

    def test_to_series_is_isochrones(self, graph):
        table = graph.reach_table([0, 240], limit=12)
        iso = graph.isochrones([0, 240], limit=12)
        res = table.to_series()
        assert res.index.names == ["start", "node"]
        _assert_same(res, iso.to_dict(), rtol=1e-6)

    def test_arrays(self, graph):
        table = graph.reach_table([0, 240], limit=12)
        assert isinstance(table, ReachTable)
        assert len(table) == 2
        assert table.offsets.dtype == np.int64
        assert table.offsets[-1] == len(table.nodes) == len(table.costs)
        assert table.nodes.dtype == np.int32
        assert table.costs.dtype == np.float32
        assert table.nbytes == (
            table.offsets.nbytes + table.nodes.nbytes + table.costs.nbytes
        )
        assert "2 starts" in repr(table)

    def test_multigraph_excludes_dummies(self):
        g = PandasGraph(
            pd.Series([0, 0, 1]),
            pd.Series([1, 1, 2]),
            weights=pd.Series([2.0, 1.0, 1.0]),
        )
        table = g.reach_table([0], limit=None)
        assert table.to_series().to_dict() == {(0, 0): 0.0, (0, 1): 1.0, (0, 2): 2.0}

    def test_empty(self, graph):
        table = graph.reach_table([], limit=10)
        assert len(table) == 0
        assert len(table.to_series()) == 0
        res = table.combine(pd.Series([], dtype=float, index=pd.Index([], dtype=int)))
        assert len(res) == 0


# -------------------------------------------------------------------------------------
# Finite weights


class TestFiniteWeights:
    @pytest.mark.parametrize("value", [np.nan, np.inf, -np.inf, None])
    def test_weights(self, value):
        with pytest.raises(ValueError, match="finite"):
            PandasGraph(
                pd.Series([0, 1]),
                pd.Series([1, 2]),
                weights=pd.Series([1.0, value]),
            )

    def test_reverse_weights(self):
        with pytest.raises(ValueError, match="finite"):
            PandasGraph(
                pd.Series([0, 1]),
                pd.Series([1, 2]),
                forward=pd.Series([True, True]),
                backward=pd.Series([True, True]),
                weights=pd.Series([1.0, 1.0]),
                reverse_weights=pd.Series([1.0, np.nan]),
            )

    def test_nullable_weights(self):
        with pytest.raises(ValueError, match="finite"):
            PandasGraph(
                pd.Series([0, 1]),
                pd.Series([1, 2]),
                weights=pd.Series([1, None], dtype="Float64"),
            )

    def test_unused_reverse_weight_may_be_nan(self):
        """A one-way edge needs no reverse weight."""
        g = PandasGraph(
            pd.Series([0, 1]),
            pd.Series([1, 2]),
            forward=pd.Series([True, True]),
            backward=pd.Series([True, False]),
            weights=pd.Series([1.0, 2.0]),
            reverse_weights=pd.Series([3.0, np.nan]),
        )
        assert g.reach(pd.Series([0.0], index=[2])).to_dict() == {2: 0.0}
        assert g.reach(pd.Series([0.0], index=[1])).to_dict() == {
            0: 3.0,
            1: 0.0,
            2: 2.0,
        }
