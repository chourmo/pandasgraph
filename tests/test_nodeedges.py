"""Tests for NodeEdges."""

import numpy as np
import pandas as pd
import pytest

from pandasgraph import NodeEdges


@pytest.fixture
def edges():
    # 1 - 2 - 3 - 4 - 5, 3 - 6 twice and a loop at 6
    return pd.DataFrame(
        {"s": [1, 3, 3, 5, 3, 6, 6], "t": [2, 2, 4, 4, 6, 3, 6]}, index=list("abcdefg")
    )


@pytest.fixture
def table(edges):
    return NodeEdges(edges, "s", "t")


def _names(mask):
    return "".join(mask.index[mask])


def test_dunders(table):
    assert len(table) == 6
    assert 6 in table and 7 not in table
    assert repr(table) == "NodeEdges(6 nodes, 7 edges)"
    assert table.nodes.name == "node" and sorted(table.nodes) == [1, 2, 3, 4, 5, 6]


def test_degree_counts_a_loop_twice(table):
    degree = table.degree()
    assert degree.sort_index().tolist() == [1, 2, 4, 2, 1, 4]
    degree[:] = 0
    assert table.degree().sum() == 14


def test_edges(table):
    res = table.edges([2, 6, 2])
    assert list(res) == ["item", "row", "reversed", "other"]
    assert res["item"].tolist() == [0, 0, 1, 1, 1, 1, 2, 2]
    assert res["row"].tolist() == [0, 1, 5, 6, 4, 6, 0, 1]
    assert res["reversed"].tolist() == [True, True, False, False] + [True] * 4
    assert res["other"].tolist() == [1, 3, 3, 6, 3, 6, 1, 3]


def test_around(table):
    assert _names(table.around([1])) == "a"
    assert _names(table.around([1], 1)) == "ab"
    assert _names(table.around([1], 2)) == "abcef"
    assert _names(table.around([1], 50)) == "abcdefg"


def test_around_through(table):
    degree = table.degree()
    through = degree.index[degree == 2]
    # stops at the junction 3
    assert _names(table.around([1], 50, through=through)) == "ab"
    # but leaves from it when it is given
    assert _names(table.around([3], 50, through=through)) == "abcdef"
    assert _names(table.around([3], 50, through=[])) == "bcef"


def test_around_both_ends(table):
    assert _names(table.around([1], ends="both")) == ""
    assert _names(table.around([1], 1, ends="both")) == "a"
    assert _names(table.around([6], ends="both")) == "g"
    assert _names(table.around([6, 3], ends="both")) == "efg"
    # an end where the search stops is reached
    assert _names(table.around([1], 50, through=[2], ends="both")) == "ab"


@pytest.mark.parametrize("dtype", ["str", "string[pyarrow]", "int64[pyarrow]", "Int32"])
def test_type_of_the_ids(edges, table, dtype):
    typed = edges.astype(dtype)
    other = NodeEdges(typed, "s", "t")
    nodes = pd.Series([2, 6, 2])
    expected = table.edges(nodes)
    res = other.edges(nodes.astype(dtype))
    assert res["row"].tolist() == expected["row"].tolist()
    assert res["other"].astype("int64").tolist() == expected["other"].tolist()
    start = pd.Series([1]).astype(dtype)
    pd.testing.assert_series_equal(other.around(start, 2), table.around([1], 2))


def test_empty():
    table = NodeEdges(pd.DataFrame({"s": [], "t": []}, dtype="int64"), "s", "t")
    assert len(table) == 0 and table.degree().empty
    assert table.edges([]).empty and table.around([], 3).empty


def test_no_node(table):
    assert table.edges([]).empty
    assert not table.around([], 3).any()


def test_errors(edges, table):
    with pytest.raises(ValueError, match=r"Nodes not in the edges: \[7, 9\]"):
        table.edges([1, 7, 9, 7])
    with pytest.raises(ValueError, match="ends"):
        table.around([1], ends="one")
    with pytest.raises(ValueError, match="steps"):
        table.around([1], -1)
    edges["t"] = edges["t"].astype("Int64").where(edges["t"] != 4)
    with pytest.raises(ValueError, match="missing"):
        NodeEdges(edges, "s", "t")


@pytest.mark.parametrize("ends", ["any", "both"])
def test_around_random(ends):
    """Same edges as a search node by node"""
    rng = np.random.default_rng(3)
    df = pd.DataFrame(rng.integers(0, 60, (80, 2)), columns=["s", "t"])
    table = NodeEdges(df, "s", "t")
    pairs = list(df.itertuples(index=False, name=None))
    for steps in range(5):
        nodes = set(rng.choice(table.nodes, 3).tolist())
        through = set(rng.choice(table.nodes, 40).tolist())
        reached, current = set(nodes), set(nodes)
        for _ in range(steps):
            new = {t for s, t in pairs if s in current}
            new |= {s for s, t in pairs if t in current}
            current = (new - reached) & through
            reached |= new
        if ends == "both":
            expected = [s in reached and t in reached for s, t in pairs]
        else:
            left = reached & (through | nodes)
            expected = [s in left or t in left for s, t in pairs]
        res = table.around(list(nodes), steps, through=list(through), ends=ends)
        assert res.tolist() == expected
