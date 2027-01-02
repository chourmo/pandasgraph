"""Searches with a limit, in the part of the graph within it."""

import numpy as np
import pandas as pd
import pytest

from pandasgraph import PandasGraph


def random_graph(directed, multigraph, seed=0, n=300):
    """Nodes in a plane, each joined to some close ones, and pairs of nodes"""
    rng = np.random.default_rng(seed)
    xy = rng.random((n, 2))
    far = np.hypot(*(xy[:, None] - xy[None]).T).T
    source, target = np.nonzero((far < 0.1) & (rng.random((n, n)) < 0.5) & (far > 0))
    if not directed:
        source, target = source[source < target], target[source < target]
    cost = far[source, target] * (1 + rng.random(len(source)))
    if multigraph:
        # parallel edges, more costly or cheaper
        source, target = np.r_[source, source[:200]], np.r_[target, target[:200]]
        cost = np.r_[cost, cost[:200] * rng.uniform(0.5, 1.5, 200)]
    ids = rng.permutation(10 * n)[:n]
    graph = PandasGraph(
        pd.Series(ids[source]),
        pd.Series(ids[target]),
        weights=pd.Series(cost),
        directed=directed,
    )
    assert graph.multigraph == multigraph
    known = graph.nodes.to_numpy()
    pairs = pd.MultiIndex.from_arrays([rng.choice(known, 3000) for _ in range(2)])
    return graph, pairs, pd.Series(rng.random(len(pairs)) * 0.6, index=pairs)


@pytest.mark.parametrize("multigraph", [False, True])
@pytest.mark.parametrize("directed", [False, True])
@pytest.mark.parametrize("chunk_size", [None, 1, 7])
def test_same_as_without_limit(directed, multigraph, chunk_size):
    graph, pairs, limits = random_graph(directed, multigraph)
    every = graph.shortest_paths(pairs).reset_index(names=["s", "t"])
    full = graph.shortest_distances(pairs)["cost"].to_numpy()
    assert (full > 0.3).any()

    # per pair, short, and beyond the whole graph
    for limit in (limits, 0.3, 100.0):
        most = limits.to_numpy() if limit is limits else limit
        kept = np.isfinite(full) & (full <= most)
        assert kept.any()
        dist = graph.shortest_distances(pairs, limit=limit, chunk_size=chunk_size)
        paths = graph.shortest_paths(pairs, limit=limit, chunk_size=chunk_size)
        assert dist.index.equals(pairs[kept])
        assert paths.index.equals(pairs[kept])
        np.testing.assert_allclose(dist["cost"], full[kept])
        np.testing.assert_allclose(paths["cost"], full[kept])
        same = every.set_index(["s", "t"])["path"]
        same = same[~same.index.duplicated()].loc[paths.index]
        assert paths["path"].tolist() == same.tolist()


def test_nothing_within_limit():
    edges = pd.DataFrame({"source": [1, 2], "target": [2, 3], "cost": 5.0})
    graph = PandasGraph.from_frame(edges, weights="cost")
    pairs = pd.MultiIndex.from_tuples([(1, 3), (2, 3)])
    assert graph.shortest_distances(pairs, limit=1).empty
    assert graph.shortest_paths(pairs, limit=1).empty
