"""Tests for merge_chains and filter_components, used by urbanstreets."""

import itertools
import logging

import pandas as pd
import pytest

from pandasgraph import (
    PandasGraph,
    filter_components,
    merge_chains,
    report,
    undirected_degrees,
)

S, T = "source", "target"


def chain_edges(nodes, flips):
    """Edges along nodes, each one from target to source if flipped."""
    return [
        (b, a) if f else (a, b)
        for (a, b), f in zip(itertools.pairwise(nodes), flips, strict=True)
    ]


def merge(df: pd.DataFrame) -> pd.DataFrame:
    """merge_chains as urbanstreets uses it: flip flagged edges, sort by id, pos."""
    df = df.copy()
    df[["id", "pos", "reversed"]] = merge_chains(df, S, T)
    rev = df["reversed"].astype(bool)
    df.loc[rev, [S, T]] = df.loc[rev, [T, S]].to_numpy()
    return df.sort_values(["id", "pos"])


def assert_chains_follow(merged: pd.DataFrame) -> None:
    """In each chain, in pos order, each edge's target is the next edge's source."""
    for _, chain in merged.groupby("id"):
        s, t = chain[S].to_list(), chain[T].to_list()
        assert all(t[k] == s[k + 1] for k in range(len(chain) - 1)), list(
            zip(s, t, strict=True)
        )


BRANCHES = {
    "both ends": [(1, 10), (1, 11), (4, 40), (4, 41)],
    "at 1": [(1, 10), (1, 11)],
    "at 4": [(4, 40), (4, 41)],
}


# -------------------------------------------------------------- merge_chains
@pytest.mark.parametrize("branches", BRANCHES.values(), ids=BRANCHES.keys())
@pytest.mark.parametrize("flips", list(itertools.product([False, True], repeat=3)))
def test_chain_any_direction(flips, branches):
    # the chain 1-2-3-4 comes first: its first edge has index 0
    df = pd.DataFrame(chain_edges([1, 2, 3, 4], flips) + branches, columns=[S, T])
    merged = merge(df)
    chain = merged.loc[merged[[S, T]].isin([2, 3]).any(axis=1)]
    assert chain["id"].nunique() == 1 and len(chain) == 3
    assert_chains_follow(merged)


@pytest.mark.parametrize("n_edges", [2, 3, 4])
@pytest.mark.parametrize("branch_at_start", [True, False])
def test_chain_to_dead_end(n_edges, branch_at_start):
    # a chain from a branch to a dead end is merged, whatever its length and the
    # direction of its edges
    nodes = list(range(1, n_edges + 2))
    branch = nodes[0] if branch_at_start else nodes[-1]
    for flips in itertools.product([False, True], repeat=n_edges):
        edges = chain_edges(nodes, flips) + [(branch, 10), (branch, 11)]
        df = pd.DataFrame(edges, columns=[S, T])
        merged = merge(df)
        chain = merged.loc[merged.index < n_edges]
        assert chain["id"].nunique() == 1 and len(chain) == n_edges, flips
        assert sorted(chain["pos"]) == list(range(n_edges)), flips
        assert_chains_follow(merged)


def test_long_chain_first_edge():
    df = pd.DataFrame(
        chain_edges([1, 2, 3, 4, 5, 6], [False] * 5)
        + [(1, 10), (1, 11), (6, 60), (6, 61)],
        columns=[S, T],
    )
    ids = merge_chains(df, S, T)
    chain = ids.iloc[:5]
    assert chain["id"].nunique() == 1
    # all five edges are travelled the same way
    assert chain["reversed"].nunique() == 1


def test_keeps_index_labels():
    edges = chain_edges([1, 2, 3, 4], [False, True, False]) + [(4, 40), (4, 41)]
    df = pd.DataFrame(edges, columns=[S, T], index=[0, 7, 3, 12, 5])
    ids = merge_chains(df, S, T)
    assert ids.index.equals(df.index)
    assert_chains_follow(merge(df))
    dropped = merge_chains(df, S, T, dropna=True)
    assert set(dropped.index) == {0, 7, 3}


def test_no_chain():
    # no node of degree 2 next to a branch: nothing to merge, no error
    df = pd.DataFrame([(1, 2), (1, 3), (1, 4)], columns=[S, T])
    ids = merge_chains(df, S, T)
    assert ids.index.equals(df.index)
    assert sorted(ids["id"]) == [0, 1, 2]
    assert (ids["pos"] == 0).all() and (~ids["reversed"].astype(bool)).all()


@pytest.mark.parametrize("n_edges", [2, 3])
def test_path_without_branch(n_edges):
    # an isolated path has no branch to start from: each edge stays alone
    nodes = list(range(1, n_edges + 2))
    df = pd.DataFrame(chain_edges(nodes, [False] * n_edges), columns=[S, T])
    ids = merge_chains(df, S, T)
    assert ids["id"].nunique() == n_edges


# ---------------------------------------------------------- filter_components
def two_components(small_first: bool) -> pd.DataFrame:
    small = [(100, 101), (101, 102)]
    main = [(1, 2), (2, 3), (3, 4), (3, 5), (5, 6)]
    rows = small + main if small_first else main + small
    return pd.DataFrame(rows, columns=[S, T])


@pytest.mark.parametrize("small_first", [True, False])
def test_filter_components_default_keeps_largest(small_first):
    df = two_components(small_first)
    graph = PandasGraph(df[S], df[T])
    kept = filter_components(df, S, T, graph=graph)
    assert len(kept) == 5 and kept[S].min() == 1


def test_filter_components_min_size():
    df = two_components(small_first=True)
    # sizes are in nodes: 3 for the small component, 6 for the main one
    assert len(filter_components(df, S, T, min_size=3)) == 7
    assert len(filter_components(df, S, T, min_size=4)) == 5


def test_undirected_degrees_columns():
    """undirected_degrees names columns with the suffix, aligned on df."""
    df = pd.DataFrame({S: [0, 1, 1], T: [1, 2, 3]}, index=[10, 20, 30])
    deg = undirected_degrees(df, S, T, suffix="_degree")
    assert list(deg.columns) == ["source_degree", "target_degree"]
    assert deg.to_dict("list") == {
        "source_degree": [1, 3, 3],
        "target_degree": [3, 1, 1],
    }
    assert list(deg.index) == [10, 20, 30]


# directed_chains


def test_directed_chains():
    from pandasgraph import directed_chains

    # 1 -> 2 -> 3 -> 4, with a branch 3 -> 5: the chain stops at 3
    df = pd.DataFrame({"s": [1, 2, 3, 3, 9], "t": [2, 3, 4, 5, 8]}, index=list("abcde"))
    res = directed_chains(df, "s", "t")
    assert res.index.tolist() == list("abcde")
    assert res.loc["a", "id"] == res.loc["b", "id"]
    assert res.loc[["a", "b"], "pos"].tolist() == [0, 1]
    assert len({res.loc["c", "id"], res.loc["d", "id"], res.loc["a", "id"]}) == 3
    assert res["id"].tolist()[0] == 0


def test_directed_chains_direction_keys_breaks():
    from pandasgraph import directed_chains

    # 1 -> 2 <- 3: opposite directions, no chain
    df = pd.DataFrame({"s": [1, 3], "t": [2, 2]})
    assert directed_chains(df, "s", "t")["id"].nunique() == 2
    # a key change or a break stops the chain
    df = pd.DataFrame({"s": [1, 2, 3], "t": [2, 3, 4], "name": ["a", "a", "b"]})
    assert directed_chains(df, "s", "t", keys=["name"])["id"].tolist() == [0, 0, 1]
    res = directed_chains(df, "s", "t", breaks=[True, False, False])
    assert res["id"].tolist() == [0, 1, 1]
    with pytest.raises(ValueError, match="length"):
        directed_chains(df, "s", "t", breaks=[True])


def test_directed_chains_cycle():
    from pandasgraph import directed_chains

    # a cycle 2 -> 3 -> 1 -> 2 starts at its first edge in the order of df
    df = pd.DataFrame({"s": [2, 1, 3], "t": [3, 2, 1]})
    res = directed_chains(df, "s", "t")
    assert res["id"].nunique() == 1
    assert res["pos"].tolist() == [0, 2, 1]


def test_node_groups():
    from pandasgraph import node_groups

    res = node_groups([5, 7, 20], [6, 6, 21])
    assert res.to_dict() == {5: 5, 6: 5, 7: 5, 20: 20, 21: 20}
    with pytest.raises(ValueError, match="length"):
        node_groups([1], [2, 3])


def test_directed_chains_numbered_by_first_edge():
    from pandasgraph import directed_chains

    # chain 3 -> 4 -> 5 starts at row 2 (its second edge is row 0), the edge
    # 7 -> 8 alone at row 1: the alone edge is the first chain
    df = pd.DataFrame({"s": [4, 7, 3], "t": [5, 8, 4]})
    res = directed_chains(df, "s", "t")
    assert res["id"].tolist() == [1, 0, 1]
    assert res["pos"].tolist() == [1, 0, 0]


# ------------------------------------------------------------- length of chains
@pytest.mark.parametrize("end", [[], [(350, 1003), (350, 1004)]])
@pytest.mark.parametrize("n_edges", [99, 100, 101, 250, 350])
def test_long_chains_are_cut_in_parts(n_edges, end):
    edges = list(itertools.pairwise(range(n_edges + 1)))
    ends = [(n_edges, b) for _, b in end]
    df = pd.DataFrame(edges + [(0, 1001), (0, 1002)] + ends, columns=[S, T])
    merged = merge(df)
    assert_chains_follow(merged)
    chain = merged.loc[merged.index < n_edges]
    sizes = sorted(chain.groupby("id").size(), reverse=True)
    full, rest = divmod(n_edges, 100)
    assert sizes == [100] * full + [rest] * (rest > 0)
    assert chain.groupby("id")["pos"].max().add(1).sum() == n_edges
    longer = merge_chains(df, S, T, max_length=1000)
    assert longer["id"].iloc[:n_edges].nunique() == 1


def test_log_of_dropped_and_merged_edges(tmp_path):
    df = pd.DataFrame([(1, 2), (2, 3), (3, 4), (1, 5), (1, 6), (8, 9)], columns=[S, T])
    with report(tmp_path / "log" / "report.log") as path:
        filter_components(df, S, T)
        merge_chains(df, S, T)
    text = path.read_text()
    assert "1 edges of 6 dropped, 2 nodes of 8, 1 components of 2" in text
    assert "merge_chains: 3 edges of 6 in 1 chains, the longest has 3 edges" in text
    assert not logging.getLogger("pandasgraph").handlers[1:]
