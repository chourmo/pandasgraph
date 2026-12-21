"""Tests for PandasGraph.aggregate, with the scipy and pandana engines."""

import sys

import numpy as np
import pandas as pd
import pytest

import pandasgraph.aggregate as agg_module
from pandasgraph import PandasGraph
from pandasgraph.aggregate import memory_budget, precompute_distance, total_memory

AGGS = ["sum", "count", "mean", "min", "max"]
DECAYS = ["flat", "linear", "exp"]

# -------------------------------------------------------------------------------------
# Fixtures and reference


def _one_way_chain() -> PandasGraph:
    """0 -> 1 -> 2, weights 1"""
    return PandasGraph(
        pd.Series([0, 1]),
        pd.Series([1, 2]),
        forward=pd.Series([True, True]),
        backward=pd.Series([False, False]),
        weights=pd.Series([1.0, 1.0]),
    )


def _random_graph(n: int = 60, m: int = 150, seed: int = 0) -> PandasGraph:
    """Directed graph with some one-way arcs and integer weights, so that
    pandana does not truncate them"""
    rng = np.random.default_rng(seed)
    s = rng.integers(0, n, m)
    t = rng.integers(0, n, m)
    keep = s != t
    s, t = s[keep], t[keep]
    forward = rng.random(len(s)) < 0.9
    backward = ~forward | (rng.random(len(s)) < 0.5)
    return PandasGraph(
        pd.Series(s * 10),
        pd.Series(t * 10),
        forward=pd.Series(forward),
        backward=pd.Series(backward),
        weights=pd.Series(rng.integers(1, 6, len(s)).astype(float)),
    )


def _random_values(g: PandasGraph, k: int = 30, seed: int = 1) -> pd.Series:
    """Integer values on random nodes, some nodes with several values"""
    rng = np.random.default_rng(seed)
    nodes = rng.choice(g.nodes.to_numpy(), k)
    return pd.Series(rng.integers(1, 50, k).astype(float), index=nodes, name="v")


def _reference(g, values, distance, agg="sum", decay="flat", direction="from"):
    """Brute force with isochrones from every node"""
    nodes = np.sort(g.nodes.to_numpy())
    iso = g.isochrones(nodes, limit=distance)
    pairs = iso.rename("d").reset_index()
    node, other = ("start", "node") if direction == "from" else ("node", "start")
    vals = values.dropna().rename("value").rename_axis(other).reset_index()
    df = pairs.merge(vals, on=other)
    decays = agg in ("sum", "mean") and distance > 0
    if decay == "linear" and decays:
        df["value"] *= 1 - df["d"] / distance
    elif decay == "exp" and decays:
        df["value"] *= np.exp(-df["d"] / distance)
    grouped = df.groupby(node)["value"]
    res = getattr(grouped, agg)()
    fill = 0 if agg in ("sum", "count") else np.nan
    return res.reindex(nodes, fill_value=fill).rename_axis("node")


def _pandana():
    return pytest.importorskip("pandana")


# -------------------------------------------------------------------------------------
# Semantics on a one-way chain


def test_sum_from_reaches_downstream_values():
    g = _one_way_chain()
    v = pd.Series([100.0, 10.0, 1.0], index=[0, 1, 2], name="v")
    res = g.aggregate(v, 5)
    assert res.to_dict() == {0: 111.0, 1: 11.0, 2: 1.0}
    assert res.name == "v"
    assert res.index.name == "node"


def test_direction_to_gets_upstream_values():
    g = _one_way_chain()
    v = pd.Series([100.0, 10.0, 1.0], index=[0, 1, 2])
    assert g.aggregate(v, 5, direction="to").to_dict() == {0: 100.0, 1: 110.0, 2: 111.0}


def test_distance_is_included():
    g = _one_way_chain()
    v = pd.Series([100.0, 10.0, 1.0], index=[0, 1, 2])
    assert g.aggregate(v, 1).to_dict() == {0: 110.0, 1: 11.0, 2: 1.0}
    assert g.aggregate(v, 0).to_dict() == {0: 100.0, 1: 10.0, 2: 1.0}


@pytest.mark.parametrize(
    "decay, expected",
    [
        ("linear", {0: 108.0, 1: 10.75, 2: 1.0}),
        (
            "exp",
            {0: 100 + 10 * np.exp(-0.25) + np.exp(-0.5), 1: 10 + np.exp(-0.25), 2: 1},
        ),
        (
            "exponential",
            {0: 100 + 10 * np.exp(-0.25) + np.exp(-0.5), 1: 10 + np.exp(-0.25), 2: 1},
        ),
    ],
)
def test_decay_formulas(decay, expected):
    g = _one_way_chain()
    v = pd.Series([100.0, 10.0, 1.0], index=[0, 1, 2])
    res = g.aggregate(v, 4, decay=decay)
    np.testing.assert_allclose(res.to_numpy(), [expected[k] for k in (0, 1, 2)])


def test_decay_does_not_change_count_min_max():
    g = _one_way_chain()
    v = pd.Series([100.0, 10.0, 1.0], index=[0, 1, 2])
    for agg in ("count", "min", "max"):
        pd.testing.assert_series_equal(
            g.aggregate(v, 4, agg=agg, decay="linear"), g.aggregate(v, 4, agg=agg)
        )


def test_mean_is_mean_of_decayed_values():
    g = _one_way_chain()
    v = pd.Series([100.0, 10.0, 1.0], index=[0, 1, 2])
    res = g.aggregate(v, 4, agg="mean", decay="linear")
    assert res[0] == pytest.approx((100 + 7.5 + 0.5) / 3)


def test_nodes_without_values():
    g = _one_way_chain()
    v = pd.Series([5.0], index=[0])
    assert g.aggregate(v, 5).to_dict() == {0: 5.0, 1: 0.0, 2: 0.0}
    count = g.aggregate(v, 5, agg="count")
    assert count.dtype == np.int64
    assert count.to_dict() == {0: 1, 1: 0, 2: 0}
    for agg in ("mean", "min", "max"):
        res = g.aggregate(v, 5, agg=agg)
        assert res[0] == 5.0
        assert res[[1, 2]].isna().all()


def test_several_values_per_node_and_nan():
    g = _one_way_chain()
    v = pd.Series([10.0, 20.0, np.nan, 5.0], index=[1, 1, 1, 2])
    assert g.aggregate(v, 5).to_dict() == {0: 35.0, 1: 35.0, 2: 5.0}
    assert g.aggregate(v, 5, agg="count").to_dict() == {0: 3, 1: 3, 2: 1}
    assert g.aggregate(v, 5, agg="mean")[0] == pytest.approx(35 / 3)
    assert g.aggregate(v, 5, agg="min")[0] == 5.0
    assert g.aggregate(v, 5, agg="max")[0] == 20.0


def test_undirected_from_equals_to():
    g = PandasGraph(
        pd.Series([0, 1, 1]), pd.Series([1, 2, 3]), weights=pd.Series([1.0, 2.0, 1.0])
    )
    v = pd.Series([1.0, 2.0, 4.0], index=[0, 2, 3])
    pd.testing.assert_series_equal(
        g.aggregate(v, 3, direction="from"), g.aggregate(v, 3, direction="to")
    )
    # 0 -> 1 -> 3 costs 2, 2 is 3 away from 0
    assert g.aggregate(v, 2).to_dict() == {0: 5.0, 1: 7.0, 2: 2.0, 3: 5.0}


def test_multigraph_uses_cheapest_arc_and_hides_dummy_nodes():
    g = PandasGraph(
        pd.Series([0, 0, 1]), pd.Series([1, 1, 2]), weights=pd.Series([3.0, 1.0, 1.0])
    )
    assert g.multigraph
    v = pd.Series([1.0, 10.0], index=[1, 2])
    res = g.aggregate(v, 1)
    assert res.index.tolist() == [0, 1, 2]
    # undirected: 2 reaches 1
    assert res.to_dict() == {0: 1.0, 1: 11.0, 2: 11.0}
    # dummy nodes have no id: the next id is not a node
    with pytest.raises(ValueError, match="not in graph"):
        g.aggregate(pd.Series([1.0], index=[3]), 1)


# -------------------------------------------------------------------------------------
# Shapes of the result


def test_dataframe_values_and_list_of_distances():
    g = _one_way_chain()
    frame = pd.DataFrame(
        {"a": [1.0, 2.0, 4.0], "b": [10.0, np.nan, 30.0]}, index=[0, 1, 2]
    )

    one = g.aggregate(frame, 1)
    assert list(one.columns) == ["a", "b"]
    assert one.loc[0].to_dict() == {"a": 3.0, "b": 10.0}

    by_distance = g.aggregate(frame["a"], [1, 2])
    assert list(by_distance.columns) == [1.0, 2.0]
    assert by_distance.columns.name == "distance"
    assert by_distance.loc[0].to_dict() == {1.0: 3.0, 2.0: 7.0}

    both = g.aggregate(frame, [1, 2])
    assert isinstance(both.columns, pd.MultiIndex)
    assert both.loc[0, ("b", 2.0)] == 40.0
    pd.testing.assert_series_equal(both[("a", 1.0)], one["a"], check_names=False)


def test_empty_values():
    g = _one_way_chain()
    res = g.aggregate(pd.Series([], dtype=float), 5)
    assert res.to_dict() == {0: 0.0, 1: 0.0, 2: 0.0}
    assert g.aggregate(pd.Series([], dtype=float), 5, agg="mean").isna().all()


# -------------------------------------------------------------------------------------
# Against the brute force reference


@pytest.mark.parametrize("agg", AGGS)
@pytest.mark.parametrize("direction", ["from", "to"])
def test_scipy_matches_reference(agg, direction):
    g = _random_graph()
    v = _random_values(g)
    for decay in DECAYS:
        res = g.aggregate(v, 7, agg=agg, decay=decay, direction=direction)
        ref = _reference(g, v, 7, agg, decay, direction)
        np.testing.assert_allclose(
            res.to_numpy(float), ref.to_numpy(float), equal_nan=True
        )


def test_chunk_size_does_not_change_results():
    g = _random_graph()
    v = _random_values(g)
    pd.testing.assert_frame_equal(
        g.aggregate(v, [3, 7], chunk_size=1), g.aggregate(v, [3, 7], chunk_size=1000)
    )


# -------------------------------------------------------------------------------------
# Arguments


@pytest.mark.parametrize(
    "kwargs, match",
    [
        ({"agg": "median"}, "agg"),
        ({"decay": "gauss"}, "decay"),
        ({"direction": "both"}, "direction"),
        ({"engine": "networkx"}, "engine"),
    ],
)
def test_invalid_choices(kwargs, match):
    g = _one_way_chain()
    with pytest.raises(ValueError, match=match):
        g.aggregate(pd.Series([1.0], index=[0]), 1, **kwargs)


@pytest.mark.parametrize("distance", [-1, np.inf, np.nan, [1, 1], [], True])
def test_invalid_distances(distance):
    g = _one_way_chain()
    with pytest.raises(ValueError):
        g.aggregate(pd.Series([1.0], index=[0]), distance)


def test_invalid_values():
    g = _one_way_chain()
    with pytest.raises(ValueError, match="not in graph"):
        g.aggregate(pd.Series([1.0], index=[99]), 1)
    with pytest.raises(ValueError, match="finite"):
        g.aggregate(pd.Series([np.inf], index=[0]), 1)
    with pytest.raises(TypeError):
        g.aggregate([1.0], 1)
    with pytest.raises(ValueError, match="node ids"):
        g.aggregate(pd.Series([1.0], index=pd.MultiIndex.from_tuples([(0, 0)])), 1)
    with pytest.raises(ValueError, match="unique"):
        g.aggregate(pd.DataFrame([[1.0, 2.0]], index=[0], columns=["a", "a"]), 1)


# -------------------------------------------------------------------------------------
# Memory budget and precompute distance


def test_memory_budget():
    assert memory_budget(2**20) == 2**20
    total = total_memory()
    if total is not None:
        assert memory_budget(0.5) == int(0.5 * total)
    for bad in (0.0, 1.5, 0, -1, True, "1G"):
        with pytest.raises(ValueError):
            memory_budget(bad)


def test_memory_budget_without_total(monkeypatch):
    monkeypatch.setattr(agg_module, "total_memory", lambda: None)
    assert memory_budget(0.5) == agg_module.FALLBACK_MEMORY // 2


def test_precompute_distance():
    g = _random_graph(n=50)
    arcs = g._reach_graph
    n = arcs.shape[0]
    assert n <= agg_module.SAMPLE_SIZE  # the sample is every node: exact counts
    assert precompute_distance(arcs, 7, 10**12) == 7
    assert precompute_distance(arcs, 7, 1) is None

    from scipy.sparse.csgraph import dijkstra

    dist = dijkstra(arcs, directed=True, limit=7)
    budget = int(dist[np.isfinite(dist)].size * agg_module.PAIR_BYTES * 0.5)
    p = precompute_distance(arcs, 7, budget)
    assert 0 < p < 7
    within = (dist <= p).sum()
    assert within * agg_module.PAIR_BYTES <= budget
    # the next distance would not fit
    after = np.sort(dist[np.isfinite(dist) & (dist > p)])[0]
    assert (dist <= after).sum() * agg_module.PAIR_BYTES > budget


# -------------------------------------------------------------------------------------
# pandana engine


@pytest.mark.parametrize("agg", AGGS)
@pytest.mark.parametrize("direction", ["from", "to"])
def test_pandana_matches_scipy(agg, direction):
    _pandana()
    g = _random_graph()
    # dummy nodes joined by arcs of weight 0, contracted for pandana
    assert g.multigraph
    v = _random_values(g)
    for decay in DECAYS:
        expected = g.aggregate(v, [3, 7], agg=agg, decay=decay, direction=direction)
        res = g.aggregate(
            v, [3, 7], agg=agg, decay=decay, direction=direction, engine="pandana"
        )
        pd.testing.assert_index_equal(res.index, expected.index)
        np.testing.assert_allclose(
            res.to_numpy(float), expected.to_numpy(float), rtol=1e-6, equal_nan=True
        )


def test_pandana_precompute_does_not_double_results():
    _pandana()
    g = _random_graph()
    v = _random_values(g)
    expected = g.aggregate(v, 7)
    for precompute in (2.0, 5.0, None, False, 9.0, 3.0):
        res = g.aggregate(v, 7, engine="pandana", precompute=precompute)
        np.testing.assert_allclose(res.to_numpy(), expected.to_numpy(), rtol=1e-6)


def test_pandana_network_is_cached():
    _pandana()
    g = _random_graph()
    v = _random_values(g)
    g.aggregate(v, 7, engine="pandana", precompute=5.0)
    net = g._pandana_networks["from"][0]
    g.aggregate(v, 3, engine="pandana", precompute=4.0)
    assert g._pandana_networks["from"][0] is net
    g.aggregate(v, 3, engine="pandana", precompute=6.0)
    assert g._pandana_networks["from"][0] is not net


@pytest.mark.parametrize("precompute", [True, 0, -1.0, np.inf])
def test_pandana_invalid_precompute(precompute):
    _pandana()
    g = _one_way_chain()
    with pytest.raises(ValueError, match="precompute"):
        g.aggregate(
            pd.Series([1.0], index=[0]), 1, engine="pandana", precompute=precompute
        )


def test_pandana_warns_for_small_weights():
    _pandana()
    g = PandasGraph(pd.Series([0, 1]), pd.Series([1, 2]), weights=pd.Series([0.2, 0.3]))
    with pytest.warns(UserWarning, match="truncates") as record:
        g.aggregate(pd.Series([1.0], index=[0]), 1, engine="pandana")
    # at the caller, not in pandasgraph
    assert record[0].filename == __file__
    g = PandasGraph(pd.Series([0, 1]), pd.Series([1, 2]), weights=pd.Series([0.2, 0.3]))
    with pytest.warns(UserWarning, match="truncates") as record:
        g.reach_k(pd.Series(0.0, index=[0]), limit=1, engine="pandana")
    assert record[0].filename == __file__


def test_pandana_missing(monkeypatch):
    monkeypatch.setitem(sys.modules, "pandana", None)
    g = _one_way_chain()
    with pytest.raises(ImportError, match="needs pandana"):
        g.aggregate(pd.Series([1.0], index=[0]), 1, engine="pandana")
