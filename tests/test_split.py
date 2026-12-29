"""Tests for split_edges."""

import numpy as np
import pandas as pd
import pytest

from pandasgraph import split_edges


@pytest.fixture
def edges():
    return pd.DataFrame(
        {"s": [1, 2, 3], "t": [2, 3, 1], "m": [10.0, 20.0, 30.0]}, index=list("abc")
    )


CUTS = pd.DataFrame(
    {"row": [2, 0, 2], "position": [25.0, 4.0, 5.0], "node": [6, 4, 5]}, index=[9, 9, 8]
)


def test_parts(edges):
    before = edges.copy()
    parts = split_edges(edges, "s", "t", "m", CUTS)
    assert list(parts) == ["row", "pos", "start", "end", "s", "t", "first", "last"]
    assert parts.index.tolist() == list("aabccc")
    assert parts["row"].tolist() == [0, 0, 1, 2, 2, 2]
    assert parts["pos"].tolist() == [0, 1, 0, 0, 1, 2]
    assert parts["start"].tolist() == [0, 4, 0, 0, 5, 25]
    assert parts["end"].tolist() == [4, 10, 20, 5, 25, 30]
    assert parts["s"].tolist() == [1, 4, 2, 3, 5, 6]
    assert parts["t"].tolist() == [4, 2, 3, 5, 6, 1]
    assert parts["first"].tolist() == [True, False, True, True, False, False]
    assert parts["last"].tolist() == [False, True, True, False, False, True]
    pd.testing.assert_frame_equal(edges, before)


def test_dropna_keeps_the_edges_cut(edges):
    whole = split_edges(edges, "s", "t", "m", CUTS)
    parts = split_edges(edges, "s", "t", "m", CUTS, dropna=True)
    pd.testing.assert_frame_equal(parts, whole.drop(index="b"))


def test_new_nodes_follow_the_largest_id(edges):
    parts = split_edges(edges, "s", "t", "m", CUTS.drop(columns="node"))
    assert parts.loc[~parts["first"], "s"].tolist() == [4, 5, 6]


@pytest.mark.parametrize("dtype", ["int64", "int64[pyarrow]", "Int32"])
def test_type_of_the_ids(edges, dtype):
    edges = edges.astype({"s": dtype, "t": dtype})
    parts = split_edges(edges, "s", "t", "m", CUTS)
    assert parts["s"].dtype == dtype and parts["t"].dtype == dtype
    assert parts["t"].tolist() == [4, 2, 3, 5, 6, 1]


def test_text_ids(edges):
    edges[["s", "t"]] = edges[["s", "t"]].astype("str")
    cuts = CUTS.assign(node=["z", "x", "y"])
    parts = split_edges(edges, "s", "t", "m", cuts)
    assert parts["s"].tolist() == ["1", "x", "2", "3", "y", "z"]
    with pytest.raises(ValueError, match="node column"):
        split_edges(edges, "s", "t", "m", CUTS.drop(columns="node"))


def test_without_cut(edges):
    parts = split_edges(edges, "s", "t", "m", CUTS.iloc[:0])
    pd.testing.assert_frame_equal(parts[["s", "t"]], edges[["s", "t"]])
    assert parts["end"].tolist() == [10, 20, 30]
    assert split_edges(edges, "s", "t", "m", CUTS.iloc[:0], dropna=True).empty
    assert split_edges(edges.iloc[:0], "s", "t", "m", CUTS.iloc[:0]).empty


@pytest.mark.parametrize(
    ("change", "message"),
    [
        ({"row": [3, 0, 2]}, "positions in df"),
        ({"row": [-1, 0, 2]}, "positions in df"),
        ({"position": [30.0, 4.0, 5.0]}, "between the ends"),
        ({"position": [0.0, 4.0, 5.0]}, "between the ends"),
        ({"position": [5.0, 4.0, 5.0]}, "twice"),
        ({"position": [np.nan, 4.0, 5.0]}, "missing"),
        ({"node": [np.nan, 4, 5]}, "missing"),
        ({"node": [6.5, 4, 5]}, "type of the ids"),
        ({"node": ["x", "y", "z"]}, "type of the ids"),
    ],
)
def test_wrong_cuts(edges, change, message):
    with pytest.raises(ValueError, match=message):
        split_edges(edges, "s", "t", "m", CUTS.assign(**change))


def test_wrong_columns(edges):
    with pytest.raises(ValueError, match="position"):
        split_edges(edges, "s", "t", "m", CUTS.drop(columns="position"))
    with pytest.raises(ValueError, match="source and target"):
        split_edges(edges.rename(columns={"s": "start"}), "start", "t", "m", CUTS)
