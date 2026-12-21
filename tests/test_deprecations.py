"""The 0.x forms deprecated in 0.16: they warn, and give their 0.x results"""

import numpy as np
import pandas as pd
import pytest

import pandasgraph as pg
from pandasgraph import PandasGraph, PandasGraphDeprecationWarning


def _chain() -> PandasGraph:
    """0 - 1 - 2 - 3, unweighted"""
    return PandasGraph(pd.Series([0, 1, 2]), pd.Series([1, 2, 3]))


def _one_way() -> PandasGraph:
    """0 -> 1 -> 2"""
    return PandasGraph(pd.Series([0, 1]), pd.Series([1, 2]), directed=True)


def _pairs(values: list, pairs: list) -> pd.Series:
    """0.x pairs: a Series of maxima indexed by (source, target)"""
    index = pd.MultiIndex.from_tuples(pairs, names=["source", "target"])
    return pd.Series(values, index=index)


def _warns(match: str):
    return pytest.warns(PandasGraphDeprecationWarning, match=match)


@pytest.fixture
def edges() -> pd.DataFrame:
    return pd.DataFrame(
        {"s": [0, 1, 2, 5], "t": [1, 2, 3, 6], "w": [1.0, 2.0, 3.0, 1.0]},
        index=[10, 11, 12, 13],
    )


# -------------------------------------------------------------------------------------
# Warning


def test_is_a_deprecation_warning():
    assert issubclass(PandasGraphDeprecationWarning, DeprecationWarning)


def test_points_at_the_caller():
    with _warns("by keyword") as record:
        _chain().reach(pd.Series(0.0, index=[0]), 1)
    assert record[0].filename == __file__


def test_says_when_removed():
    with _warns("removed in pandasgraph 1.0"):
        _ = _chain().G


# -------------------------------------------------------------------------------------
# Positional arguments


def test_constructor_positional():
    with _warns("give forward, backward, weights by keyword"):
        g = PandasGraph(
            pd.Series([0, 1]),
            pd.Series([1, 2]),
            pd.Series([True, True]),
            pd.Series([False, False]),
            pd.Series([2.0, 3.0]),
        )
    assert g.directed and g.weighted


def test_too_many_positional():
    with pytest.raises(TypeError, match="at most"):
        _chain().reach(pd.Series(0.0, index=[0]), 1, 1, False, "x")


def test_positional_and_keyword():
    with pytest.raises(TypeError, match="multiple values for 'limit'"):
        _chain().reach(pd.Series(0.0, index=[0]), 1, limit=2)


def test_reach_positional():
    starts = pd.Series(0.0, index=[1])
    with _warns("give limit, chunk_size, reverse by keyword|reverse is replaced"):
        res = _one_way().reach(starts, None, None, True)
    assert res.to_dict() == {0: 1.0, 1: 0.0}


def test_methods_positional():
    g = _chain()
    with _warns("by keyword"):
        assert g.to_external(np.array([-1]), -1).tolist() == [-1]
    with _warns("by keyword"):
        assert list(g.edges("a", "b").columns) == ["a", "b"]
    with _warns("by keyword"):
        assert g.reach_k(pd.Series(0.0, index=[0]), 2)["cost"].notna().all()
    with _warns("by keyword"):
        assert g.aggregate(pd.Series(1.0, index=[0]), 1, "count").tolist() == [
            1,
            1,
            0,
            0,
        ]
    with _warns("by keyword|reverse is replaced"):
        table = g.reach_table([0], 2, None, False)
    with _warns("by keyword"):
        assert table.combine(pd.Series(0.0, index=[0]), 1).to_dict() == {
            0: 0.0,
            1: 1.0,
        }


# -------------------------------------------------------------------------------------
# Renamed names


def test_g_is_matrix():
    g = _chain()
    with _warns("G is renamed matrix"):
        assert g.G is g.matrix


@pytest.mark.parametrize("name", ["graph_with_mask", "MergeIds"])
def test_module_names(name):
    """They warn when called, once"""
    assert callable(getattr(pg, name))
    assert name not in pg.__all__


def test_szudzik_pairing():
    with _warns("leaves the public API"):
        assert callable(pg.szudzik_pairing)
    assert "szudzik_pairing" not in pg.__all__


def test_graph_with_mask(edges):
    with _warns("PandasGraph.from_frame") as record:
        g = pg.graph_with_mask(edges, "s", "t", weights="w", mask=edges["w"] > 1)
    assert sorted(g.nodes) == [1, 2, 3]
    assert len(record) == 1


def test_component_border_nodes():
    g = PandasGraph(pd.Series([0, 2]), pd.Series([1, 3]))
    with _warns("component_deadends"):
        borders = g.component_border_nodes()
    assert borders.index.name == "comp_id"
    assert sorted(sorted(v) for v in borders["node_id"]) == [[0, 1], [2, 3]]


def test_merge_ids(edges):
    with _warns("merge_chains") as record:
        ids = pg.MergeIds(edges, "s", "t").ids()
    assert len(record) == 1
    pd.testing.assert_frame_equal(ids, pg.merge_chains(edges, "s", "t"))


# -------------------------------------------------------------------------------------
# Limits


def test_limit_false():
    with _warns("limit=None"):
        res = _chain().reach(pd.Series(0.0, index=[0]), limit=False)
    assert res.tolist() == [0.0, 1.0, 2.0, 3.0]


@pytest.mark.parametrize("method", ["shortest_paths", "shortest_distances"])
def test_series_pairs(method):
    pairs = _pairs([np.inf, 5.0], [(0, 3), (3, 1)])
    with _warns("give pairs as a MultiIndex"):
        res = getattr(_chain(), method)(pairs)
    assert res["distance"].tolist() == [3.0, 2.0]
    assert res["base_distance"].tolist() == [np.inf, 5.0]
    assert res.index.names == ["source", "target"]


@pytest.mark.parametrize("method", ["shortest_paths", "shortest_distances"])
def test_series_pairs_limit_true(method):
    """limit=True: the values of pairs are their maxima"""
    pairs = _pairs([2.0, 3.0, 1.0], [(0, 3), (0, 3), (1, 3)])
    with _warns("give pairs as a MultiIndex"):
        res = getattr(_chain(), method)(pairs, limit=True)
    assert list(res.index) == [(0, 3)]
    assert res["base_distance"].tolist() == [3.0]


def test_series_starts_isochrones():
    starts = pd.Series(0.0, index=pd.Index([0], name="source"))
    with _warns("give starts as node ids"):
        res = _chain().isochrones(starts, limit=1)
    assert res.index.names == ["source", "target"]
    assert res.name is None
    assert res.to_dict() == {(0, 0): 0.0, (0, 1): 1.0}


def test_series_starts_isochrones_limit_true():
    starts = pd.Series([1.0, 0.0], index=[0, 3])
    with _warns("give starts as node ids"):
        res = _chain().isochrones(starts, limit=True)
    assert sorted(res.index) == [(0, 0), (0, 1), (3, 3)]


# -------------------------------------------------------------------------------------
# reverse is direction


def test_reverse_reach_table():
    g = _one_way()
    with _warns("reverse is replaced by direction"):
        table = g.reach_table([1], 5, reverse=True)
    assert table.direction == "from"
    with _warns("ReachTable.reverse"):
        assert table.reverse
    expected = g.reach(pd.Series(0.0, index=[1]), direction="from")
    pd.testing.assert_series_equal(table.combine(pd.Series(0.0, index=[1])), expected)


@pytest.mark.parametrize("reverse", [False, True])
def test_reverse_reach_k(reverse):
    g = _one_way()
    starts = pd.Series(0.0, index=[1])
    with _warns("reverse is replaced by direction"):
        res = g.reach_k(starts, reverse=reverse)
    direction = "from" if reverse else "to"
    pd.testing.assert_frame_equal(res, g.reach_k(starts, direction=direction))


# -------------------------------------------------------------------------------------
# Indicators


def test_filter_components_comp_size(edges):
    with _warns("min_size"):
        res = pg.filter_components(edges, "s", "t", comp_size=0)
    pd.testing.assert_frame_equal(res, pg.filter_components(edges, "s", "t"))
    with _warns("min_size"):
        res = pg.filter_components(edges, "s", "t", comp_size=2)
    assert len(res) == 4


def test_indicators_positional_graph(edges):
    g = PandasGraph(edges["s"], edges["t"])
    with _warns("by keyword"):
        res = pg.components(edges, "s", "t", g)
    pd.testing.assert_series_equal(res, pg.components(edges, "s", graph=g))
    with _warns("by keyword"):
        res = pg.undirected_degrees(edges, "s", "t", g, "_d")
    assert list(res.columns) == ["s_d", "t_d"]


def test_is_deadend_series(edges):
    g = PandasGraph(edges["s"], edges["t"])
    with _warns("is_deadend"):
        res = pg.is_deadend(edges["s"], edges["t"], g)
    pd.testing.assert_series_equal(res, pg.is_deadend(edges, "s", "t"))
