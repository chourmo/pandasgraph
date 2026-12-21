"""The 0.x forms, deprecated in 0.16 and removed in 1.0, fail clearly"""

import warnings

import numpy as np
import pandas as pd
import pytest

import pandasgraph as pg
from pandasgraph import PandasGraph, PandasGraphDeprecationWarning
from pandasgraph._deprecation import deprecated


def _chain() -> PandasGraph:
    """0 - 1 - 2 - 3, unweighted"""
    return PandasGraph(pd.Series([0, 1, 2]), pd.Series([1, 2, 3]))


@pytest.fixture
def edges() -> pd.DataFrame:
    return pd.DataFrame(
        {"s": [0, 1, 2, 5], "t": [1, 2, 3, 6], "w": [1.0, 2.0, 3.0, 1.0]},
        index=[10, 11, 12, 13],
    )


# -------------------------------------------------------------------------------------
# Warning kept for later deprecations


def test_warning_class():
    assert issubclass(PandasGraphDeprecationWarning, DeprecationWarning)
    assert "PandasGraphDeprecationWarning" in pg.__all__


def test_deprecated_points_at_the_caller():
    with warnings.catch_warnings(record=True) as record:
        warnings.simplefilter("always")
        deprecated("x is replaced by y")
    assert record[0].category is PandasGraphDeprecationWarning
    assert record[0].filename == __file__
    assert "removed in pandasgraph 2.0" in str(record[0].message)


# -------------------------------------------------------------------------------------
# Positional arguments


def test_constructor_positional():
    with pytest.raises(TypeError, match="positional"):
        PandasGraph(
            pd.Series([0, 1]),
            pd.Series([1, 2]),
            pd.Series([True, True]),
        )


@pytest.mark.parametrize(
    "call",
    [
        lambda g: g.reach(pd.Series(0.0, index=[0]), 1),
        lambda g: g.to_external(np.array([-1]), -1),
        lambda g: g.edges("a", "b"),
        lambda g: g.reach_k(pd.Series(0.0, index=[0]), 2),
        lambda g: g.aggregate(pd.Series(1.0, index=[0]), 1, "count"),
        lambda g: g.reach_table([0], 2, "to"),
        lambda g: g.isochrones([0], 1),
        lambda g: g.shortest_distances(pd.MultiIndex.from_tuples([(0, 1)]), 1),
        lambda g: g.reach_table([0], 2).combine(pd.Series(0.0, index=[0]), 1),
    ],
)
def test_methods_positional(call):
    with pytest.raises(TypeError, match="positional"):
        call(_chain())


def test_indicators_positional_graph(edges):
    g = PandasGraph(edges["s"], edges["t"])
    for func in (pg.components, pg.filter_components, pg.undirected_degrees):
        with pytest.raises(TypeError, match="positional"):
            func(edges, "s", "t", g)


# -------------------------------------------------------------------------------------
# Removed names and arguments


@pytest.mark.parametrize(
    "name", ["graph_with_mask", "MergeIds", "szudzik_pairing", "G"]
)
def test_removed_names(name):
    with pytest.raises(AttributeError):
        getattr(pg, name)


def test_removed_attributes():
    g = _chain()
    with pytest.raises(AttributeError):
        _ = g.G
    with pytest.raises(AttributeError):
        g.component_border_nodes()
    with pytest.raises(AttributeError):
        _ = g.reach_table([0], 2).reverse


@pytest.mark.parametrize(
    "call",
    [
        lambda g: g.reach(pd.Series(0.0, index=[0]), reverse=True),
        lambda g: g.reach_table([0], 2, reverse=True),
        lambda g: g.reach_k(pd.Series(0.0, index=[0]), reverse=True),
    ],
)
def test_reverse(call):
    with pytest.raises(TypeError, match="reverse"):
        call(_chain())


def test_filter_components_comp_size(edges):
    with pytest.raises(TypeError, match="comp_size"):
        pg.filter_components(edges, "s", "t", comp_size=0)


def test_is_deadend_series(edges):
    g = PandasGraph(edges["s"], edges["t"])
    with pytest.raises(TypeError, match="DataFrame of edges"):
        pg.is_deadend(edges["s"], edges["t"], g)


# -------------------------------------------------------------------------------------
# Limits, pairs and starts


@pytest.mark.parametrize("limit", [False, True])
def test_limit_bool(limit):
    with pytest.raises(ValueError, match="None or a non-negative number"):
        _chain().reach(pd.Series(0.0, index=[0]), limit=limit)


@pytest.mark.parametrize("method", ["shortest_paths", "shortest_distances"])
def test_series_pairs(method):
    index = pd.MultiIndex.from_tuples([(0, 3), (3, 1)], names=["source", "target"])
    pairs = pd.Series([np.inf, 5.0], index=index)
    with pytest.raises(TypeError, match="MultiIndex"):
        getattr(_chain(), method)(pairs)


@pytest.mark.parametrize("method", ["shortest_paths", "shortest_distances"])
def test_limit_true_pairs(method):
    pairs = pd.MultiIndex.from_tuples([(0, 3)])
    with pytest.raises(ValueError, match="None or a non-negative number"):
        getattr(_chain(), method)(pairs, limit=True)


def test_series_starts_isochrones():
    """A Series of start costs is refused: its values are not node ids"""
    with pytest.raises(TypeError, match="starts are node ids"):
        _chain().isochrones(pd.Series(0.0, index=[3]), limit=1)
