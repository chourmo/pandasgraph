"""Tests for PandasGraph core functionality."""

import numpy as np
import pandas as pd
import pyarrow as pa
import pytest

from pandasgraph.pandasgraph import PandasGraph

# -------------------------------------------------------------------------------------
# Fixtures


@pytest.fixture
def simple_undirected():
    """Triangle: 0-1-2-0, undirected, unweighted."""
    sources = pd.Series([0, 1, 2])
    targets = pd.Series([1, 2, 0])
    return PandasGraph(sources, targets)


@pytest.fixture
def chain_undirected():
    """Chain: 0-1-2-3, undirected, unweighted."""
    sources = pd.Series([0, 1, 2])
    targets = pd.Series([1, 2, 3])
    return PandasGraph(sources, targets)


@pytest.fixture
def simple_weighted():
    """Triangle: 0-1 (w=1), 1-2 (w=2), 2-0 (w=3), undirected."""
    sources = pd.Series([0, 1, 2])
    targets = pd.Series([1, 2, 0])
    weights = pd.Series([1.0, 2.0, 3.0])
    return PandasGraph(sources, targets, weights=weights)


@pytest.fixture
def simple_directed():
    """Directed: 0->1, 1->2 (both forward only)."""
    sources = pd.Series([0, 1])
    targets = pd.Series([1, 2])
    forward = pd.Series([True, True])
    backward = pd.Series([False, False])
    return PandasGraph(sources, targets, forward=forward, backward=backward)


@pytest.fixture
def bidi_directed():
    """Bidirectional directed: 0<->1, 1->2 only."""
    sources = pd.Series([0, 1])
    targets = pd.Series([1, 2])
    forward = pd.Series([True, True])
    backward = pd.Series([True, False])
    return PandasGraph(sources, targets, forward=forward, backward=backward)


@pytest.fixture
def disconnected():
    """Two disconnected components: 0-1 and 2-3."""
    sources = pd.Series([0, 2])
    targets = pd.Series([1, 3])
    return PandasGraph(sources, targets)


@pytest.fixture
def multigraph():
    """Two parallel edges between 0 and 1 (unweighted multigraph)."""
    sources = pd.Series([0, 0])
    targets = pd.Series([1, 1])
    weights = pd.Series([1.0, 2.0])
    return PandasGraph(sources, targets, weights=weights)


# -------------------------------------------------------------------------------------
# Construction & Validation


class TestConstruction:
    def test_basic_construction(self, simple_undirected):
        g = simple_undirected
        assert g.G is not None
        assert not g.directed
        assert not g.weighted
        assert not g.multigraph

    def test_weighted_flag(self, simple_weighted):
        assert simple_weighted.weighted

    def test_directed_flag(self, simple_directed):
        assert simple_directed.directed

    def test_multigraph_flag(self, multigraph):
        assert multigraph.multigraph

    def test_mismatched_sources_targets(self):
        with pytest.raises(ValueError, match="same length"):
            PandasGraph(pd.Series([0, 1]), pd.Series([1]))

    def test_mismatched_weights(self):
        with pytest.raises(ValueError, match="same length"):
            PandasGraph(pd.Series([0, 1]), pd.Series([1, 2]), weights=pd.Series([1.0]))

    def test_mismatched_forward(self):
        with pytest.raises(ValueError, match="same length"):
            PandasGraph(
                pd.Series([0, 1]),
                pd.Series([1, 2]),
                forward=pd.Series([True]),
                backward=pd.Series([True, False]),
            )

    def test_mismatched_reverse_weights(self):
        with pytest.raises(ValueError, match="same length"):
            PandasGraph(
                pd.Series([0, 1]),
                pd.Series([1, 2]),
                weights=pd.Series([1.0, 2.0]),
                reverse_weights=pd.Series([1.0]),
            )

    def test_non_contiguous_node_ids(self):
        """Nodes with gaps in IDs (e.g. 0, 5, 10) should work."""
        sources = pd.Series([0, 5])
        targets = pd.Series([5, 10])
        g = PandasGraph(sources, targets)
        nodes = g.nodes.values
        assert set(nodes) == {0, 5, 10}

    def test_graph_shape(self, simple_undirected):
        n = len(simple_undirected.nodes)
        assert simple_undirected.G.shape == (n, n)


# -------------------------------------------------------------------------------------
# Node Mapping


class TestNodeMapping:
    def test_to_internal_round_trip(self, simple_undirected):
        g = simple_undirected
        external = pd.Series([0, 1, 2])
        internal = g.to_internal(external)
        recovered = g.to_external(internal)
        np.testing.assert_array_equal(recovered, external.to_numpy())

    def test_to_internal_list(self, simple_undirected):
        g = simple_undirected
        internal = g.to_internal([0, 1])
        assert isinstance(internal, np.ndarray)
        assert len(internal) == 2

    def test_to_internal_array(self, simple_undirected):
        g = simple_undirected
        internal = g.to_internal(np.array([0, 1, 2]))
        assert isinstance(internal, np.ndarray)

    def test_to_internal_invalid_type(self, simple_undirected):
        with pytest.raises(ValueError):
            simple_undirected.to_internal("bad")

    def test_to_external_guard(self, simple_undirected):
        """Guard value should pass through unchanged."""
        g = simple_undirected
        internal = np.array([-9999, 0])
        result = g.to_external(internal, guard=-9999)
        assert result[0] == -9999

    def test_to_internal_none(self, simple_undirected):
        assert simple_undirected.to_internal(None) is None

    def test_to_external_none(self, simple_undirected):
        assert simple_undirected.to_external(None) is None


# -------------------------------------------------------------------------------------
# Nodes & Edges


class TestNodesEdges:
    def test_nodes_triangle(self, simple_undirected):
        nodes = simple_undirected.nodes
        assert set(nodes.values) == {0, 1, 2}

    def test_nodes_multigraph_excludes_dummies(self, multigraph):
        nodes = multigraph.nodes
        assert set(nodes.values) == {0, 1}

    def test_edges_undirected(self, simple_undirected):
        df = simple_undirected.edges()
        assert "source" in df.columns and "target" in df.columns
        # Triangle 0-1-2 has 3 edges
        assert len(df) == 3

    def test_edges_multigraph(self, multigraph):
        """Dummy nodes should be collapsed; two parallel edges visible."""
        df = multigraph.edges()
        assert set(df["source"]).issubset({0, 1})
        assert set(df["target"]).issubset({0, 1})
        assert len(df) == 2

    def test_edges_custom_names(self, simple_undirected):
        df = simple_undirected.edges(source_name="s", target_name="t")
        assert "s" in df.columns and "t" in df.columns


# -------------------------------------------------------------------------------------
# Degrees


class TestDegrees:
    def test_degree_triangle(self, simple_undirected):
        """Each node in a triangle has degree 2."""
        deg = simple_undirected.degree()
        assert set(deg.index) == {0, 1, 2}
        assert all(deg == 2)

    def test_degree_chain(self, chain_undirected):
        """Chain 0-1-2-3: endpoints have degree 1, internals have degree 2."""
        deg = chain_undirected.degree()
        assert deg[0] == 1
        assert deg[1] == 2
        assert deg[2] == 2
        assert deg[3] == 1

    def test_in_out_degree_directed(self, simple_directed):
        """0->1->2: node 0 in=0 out=1, node 1 in=1 out=1, node 2 in=1 out=0."""
        in_deg, out_deg = simple_directed.in_out_degree()
        assert in_deg[0] == 0
        assert in_deg[1] == 1
        assert in_deg[2] == 1
        assert out_deg[0] == 1
        assert out_deg[1] == 1
        assert out_deg[2] == 0

    def test_in_degree_matches_in_out(self, simple_directed):
        in_deg = simple_directed.in_degree()
        in_deg2, _ = simple_directed.in_out_degree()
        pd.testing.assert_series_equal(in_deg.sort_index(), in_deg2.sort_index())

    def test_out_degree_matches_in_out(self, simple_directed):
        out_deg = simple_directed.out_degree()
        _, out_deg2 = simple_directed.in_out_degree()
        pd.testing.assert_series_equal(out_deg.sort_index(), out_deg2.sort_index())

    def test_degree_sum_equals_twice_edges(self, simple_undirected):
        """For undirected graph, sum of degrees = 2 * number of edges."""
        deg_sum = simple_undirected.degree().sum()
        n_edges = simple_undirected.G.nnz
        assert deg_sum == 2 * n_edges


# -------------------------------------------------------------------------------------
# Deadends


class TestDeadends:
    def test_deadends_chain(self, chain_undirected):
        """Chain 0-1-2-3: nodes 0 and 3 are deadends."""
        deadends = chain_undirected.deadends()
        assert set(deadends) == {0, 3}

    def test_no_deadends_triangle(self, simple_undirected):
        """Triangle has no deadends (all degree 2)."""
        deadends = simple_undirected.deadends()
        assert len(deadends) == 0

    def test_deadends_directed(self, simple_directed):
        """0->1->2: nodes 0 (in=0, out=1) and 2 (in=1, out=0) are deadends."""
        deadends = simple_directed.deadends()
        assert set(deadends) == {0, 2}


# -------------------------------------------------------------------------------------
# Connected Components


class TestComponents:
    def test_single_component(self, simple_undirected):
        comp = simple_undirected.components()
        assert comp.nunique() == 1

    def test_two_components(self, disconnected):
        comp = disconnected.components()
        assert comp.nunique() == 2

    def test_component_covers_all_nodes(self, disconnected):
        comp = disconnected.components()
        assert set(comp.index) == {0, 1, 2, 3}

    def test_component_border_nodes(self, disconnected):
        """Border nodes of a chain component are the deadend nodes."""
        borders = disconnected.component_border_nodes()
        # Each component (0-1 and 2-3) has 2 border nodes
        total_border = sum(len(v) for v in borders["node_id"])
        assert total_border == 4


# -------------------------------------------------------------------------------------
# Shortest Paths & Distances


def _make_pairs(source_target_list):
    """Helper to create a MultiIndex Series for path queries."""
    idx = pd.MultiIndex.from_tuples(source_target_list, names=["source", "target"])
    return pd.Series(np.inf, index=idx)


class TestShortestPaths:
    def test_unweighted_distance(self, chain_undirected):
        """Chain 0-1-2-3: distance from 0 to 3 should be 3 hops (weight 1 per edge)."""
        pairs = _make_pairs([(0, 3)])
        result = chain_undirected.shortest_paths(pairs)
        assert result.loc[(0, 3), "distance"] == 3.0

    def test_path_contains_endpoints(self, chain_undirected):
        pairs = _make_pairs([(0, 3)])
        result = chain_undirected.shortest_paths(pairs)
        path = result.loc[(0, 3), "path"]
        assert path[0] == 0
        assert path[-1] == 3

    def test_path_intermediate_nodes(self, chain_undirected):
        """Path from 0 to 3 in a chain must go through 1 and 2."""
        pairs = _make_pairs([(0, 3)])
        result = chain_undirected.shortest_paths(pairs)
        path = list(result.loc[(0, 3), "path"])
        assert path == [0, 1, 2, 3]

    def test_weighted_shortest_path(self):
        """Weighted: prefer cheaper path."""
        # Graph: 0--1 (weight 10), 0--2 (weight 1), 2--1 (weight 1)
        # Shortest 0->1: via 2, total cost 2
        sources = pd.Series([0, 0, 2])
        targets = pd.Series([1, 2, 1])
        weights = pd.Series([10.0, 1.0, 1.0])
        g = PandasGraph(sources, targets, weights=weights)
        pairs = _make_pairs([(0, 1)])
        result = g.shortest_paths(pairs)
        assert result.loc[(0, 1), "distance"] == 2.0
        path = list(result.loc[(0, 1), "path"])
        assert path == [0, 2, 1]

    def test_no_path_excluded(self, disconnected):
        """No path between disconnected nodes: result is empty or distance=inf."""
        pairs = _make_pairs([(0, 2)])
        result = disconnected.shortest_paths(pairs)
        # Disconnected pairs should be filtered out (distance == inf)
        assert len(result) == 0 or result.loc[(0, 2), "distance"] == np.inf

    def test_shortest_distances_matches_paths(self, chain_undirected):
        """shortest_distances should agree with shortest_paths distances."""
        pairs = _make_pairs([(0, 3), (0, 1)])
        paths_result = chain_undirected.shortest_paths(pairs)
        dist_result = chain_undirected.shortest_distances(pairs)
        for key in paths_result.index:
            assert paths_result.loc[key, "distance"] == dist_result.loc[key, "distance"]

    def test_limit_filters_long_paths(self, chain_undirected):
        """With limit=2, path of length 3 (0->3) should be excluded."""
        pairs = _make_pairs([(0, 3), (0, 1)])
        pairs[:] = 2.0  # set base distance limit to 2
        result = chain_undirected.shortest_paths(pairs, limit=2.0)
        assert (0, 3) not in result.index
        assert (0, 1) in result.index


# -------------------------------------------------------------------------------------
# Bidirectional Directed Graph


class TestBidirectionalDirected:
    def test_bidi_has_reverse_edges(self, bidi_directed):
        """0<->1 should allow travel both ways; 1->2 only one way."""
        pairs_forward = _make_pairs([(0, 2)])
        result = bidi_directed.shortest_paths(pairs_forward)
        assert (0, 2) in result.index

        # 2->0 should not be reachable since 1->2 is one-way
        pairs_reverse = _make_pairs([(2, 0)])
        result_r = bidi_directed.shortest_paths(pairs_reverse)
        assert len(result_r) == 0


# -------------------------------------------------------------------------------------
# Multigraph


class TestMultigraph:
    def test_multigraph_nodes(self, multigraph):
        """Nodes property should only return real nodes, not dummy nodes."""
        nodes = multigraph.nodes
        assert set(nodes.values) == {0, 1}

    def test_multigraph_shortest_path(self, multigraph):
        """Shortest path should use minimum-weight edge."""
        pairs = _make_pairs([(0, 1)])
        result = multigraph.shortest_paths(pairs)
        # Minimum weight edge is 1.0
        assert result.loc[(0, 1), "distance"] == 1.0


# -------------------------------------------------------------------------------------
# Isochrones


@pytest.fixture
def sparse_ids():
    """Weighted chain with node ids that are not 0..n-1:
    10 -1- 20 -2- 30 -1- 40, and 30 -5- 50 -1- 60."""
    sources = pd.Series([10, 20, 30, 30, 50])
    targets = pd.Series([20, 30, 40, 50, 60])
    weights = pd.Series([1.0, 2.0, 1.0, 5.0, 1.0])
    return PandasGraph(sources, targets, weights=weights)


def _starts(values: dict) -> pd.Series:
    return pd.Series(values, index=pd.Index(list(values), name="source"), dtype=float)


class TestIsochrones:
    def test_no_limit(self, sparse_ids):
        res = sparse_ids.isochrones(_starts({10: 0}))
        assert res.index.names == ["source", "target"]
        assert res.to_dict() == {
            (10, 10): 0.0,
            (10, 20): 1.0,
            (10, 30): 3.0,
            (10, 40): 4.0,
            (10, 50): 8.0,
            (10, 60): 9.0,
        }

    def test_numeric_limit(self, sparse_ids):
        # same limit for every start, start values are ignored
        res = sparse_ids.isochrones(_starts({10: 100, 60: 100}), limit=3)
        assert sorted(res.index) == [(10, 10), (10, 20), (10, 30), (60, 50), (60, 60)]

    def test_limit_per_start(self, sparse_ids):
        res = sparse_ids.isochrones(_starts({10: 3.5, 60: 1}), limit=True)
        assert sorted(res.index) == [(10, 10), (10, 20), (10, 30), (60, 50), (60, 60)]
        assert res.loc[(10, 30)] == 3.0

    def test_limit_per_start_many(self, sparse_ids):
        # more starts than bins: each start keeps its own limit
        starts = _starts({10: 1, 20: 2, 30: 1, 40: 4, 50: 0.5, 60: 9})
        res = sparse_ids.isochrones(starts, limit=True)
        for (source, _), distance in res.items():
            assert distance <= starts.loc[source]
        assert (60, 10) in res.index and (50, 30) not in res.index

    def test_directed(self, simple_directed):
        res = simple_directed.isochrones(_starts({1: 0}))
        assert sorted(res.index) == [(1, 1), (1, 2)]

    def test_multigraph_excludes_dummies(self, multigraph):
        res = multigraph.isochrones(_starts({0: 0}))
        assert res.to_dict() == {(0, 0): 0.0, (0, 1): 1.0}

    @pytest.mark.parametrize("node", [15, 1000, -1])
    def test_unknown_start(self, sparse_ids, node):
        with pytest.raises(ValueError, match="not in graph"):
            sparse_ids.isochrones(_starts({node: 1}))


# -------------------------------------------------------------------------------------
# Limits, zero distances, unknown nodes, weights


class TestLimit:
    def test_numeric_limit_ignores_pair_values(self, chain_undirected):
        """A numeric limit is the same for every pair, pair values are not limits."""
        pairs = _make_pairs([(0, 3)])
        pairs[:] = 1.0
        paths = chain_undirected.shortest_paths(pairs, limit=10)
        dist = chain_undirected.shortest_distances(pairs, limit=10)
        assert paths.loc[(0, 3), "distance"] == 3.0
        assert dist.loc[(0, 3), "distance"] == 3.0

    def test_numeric_limit_drops_further_pairs(self, chain_undirected):
        pairs = _make_pairs([(0, 1), (0, 3)])
        dist = chain_undirected.shortest_distances(pairs, limit=2)
        assert list(dist.index) == [(0, 1)]

    def test_numpy_number_limit(self, chain_undirected):
        pairs = _make_pairs([(0, 3)])
        dist = chain_undirected.shortest_distances(pairs, limit=np.int64(3))
        assert dist.loc[(0, 3), "distance"] == 3.0

    def test_invalid_limit(self, chain_undirected):
        with pytest.raises(ValueError, match="limit"):
            chain_undirected.shortest_distances(_make_pairs([(0, 3)]), limit="3")

    @pytest.mark.parametrize("method", ["shortest_paths", "shortest_distances"])
    def test_limit_per_pair(self, chain_undirected, method):
        """limit=True: each pair's value is its own maximum distance."""
        pairs = _make_pairs([(0, 3), (1, 3), (2, 3)])
        pairs[:] = [2.0, 2.0, 2.0]
        res = getattr(chain_undirected, method)(pairs, limit=True)
        assert sorted(res.index) == [(1, 3), (2, 3)]

    def test_no_limit_keeps_unreachable_distances(self, disconnected):
        dist = disconnected.shortest_distances(_make_pairs([(0, 2)]))
        assert dist.loc[(0, 2), "distance"] == np.inf


class TestZeroDistance:
    @pytest.fixture
    def zero_edge(self):
        """0 -0- 1 -1- 2: an edge of weight 0."""
        return PandasGraph(
            pd.Series([0, 1]), pd.Series([1, 2]), weights=pd.Series([0.0, 1.0])
        )

    def test_paths_keep_zero_distance(self, zero_edge):
        pairs = _make_pairs([(0, 1), (0, 2)])
        paths = zero_edge.shortest_paths(pairs)
        assert paths.loc[(0, 1), "distance"] == 0.0
        assert list(paths.loc[(0, 1), "path"]) == [0, 1]

    def test_paths_match_distances(self, zero_edge):
        pairs = _make_pairs([(0, 1), (0, 2), (2, 2)])
        paths = zero_edge.shortest_paths(pairs)
        dist = zero_edge.shortest_distances(pairs)
        assert sorted(paths.index) == sorted(dist.index)

    def test_padding_dropped(self, chain_undirected):
        """Sources with fewer targets are padded: padding must not appear."""
        pairs = _make_pairs([(0, 1), (0, 2), (0, 3), (3, 2)])
        paths = chain_undirected.shortest_paths(pairs)
        assert sorted(paths.index) == sorted(pairs.index)


class TestUnknownNodes:
    @pytest.mark.parametrize("pair", [(2, 0), (0, 2), (99, 0), (0, 99), (-1, 0)])
    @pytest.mark.parametrize("method", ["shortest_paths", "shortest_distances"])
    def test_unknown_pair_node(self, method, pair):
        # nodes 0, 1 and 5: 2 is inside the id range but not a node
        g = PandasGraph(pd.Series([0, 1]), pd.Series([1, 5]))
        with pytest.raises(ValueError, match="not in graph"):
            getattr(g, method)(_make_pairs([pair]))

    def test_to_internal_unknown(self, simple_undirected):
        with pytest.raises(ValueError, match=r"not in graph: \[7\]"):
            simple_undirected.to_internal([0, 7])

    def test_negative_ids(self):
        g = PandasGraph(pd.Series([-1, 0]), pd.Series([0, 1]))
        assert g.nodes.tolist() == [-1, 0, 1]
        assert g._internal_map is None
        with pytest.raises(ValueError, match=r"not in graph: \[-2\]"):
            g.to_internal([-2])


class TestWeights:
    def test_unweighted_multigraph_distance(self):
        """Parallel unweighted edges: one hop, not two through the dummy node."""
        g = PandasGraph(pd.Series([0, 0, 1]), pd.Series([1, 1, 2]))
        dist = g.shortest_distances(_make_pairs([(0, 1), (0, 2)]))
        assert dist["distance"].to_dict() == {(0, 1): 1.0, (0, 2): 2.0}
        res = g.isochrones(_starts({0: 0}))
        assert res.to_dict() == {(0, 0): 0.0, (0, 1): 1.0, (0, 2): 2.0}

    def test_unweighted_multigraph_properties(self):
        g = PandasGraph(pd.Series([0, 0, 1]), pd.Series([1, 1, 2]))
        assert not g.weighted
        assert g.components().nunique() == 1
        assert set(g.nodes) == {0, 1, 2}

    def test_directed_weights_without_reverse(self):
        """Backward arcs cost their weights when reverse_weights is None."""
        g = PandasGraph(
            pd.Series([0, 1]),
            pd.Series([1, 2]),
            forward=pd.Series([True, True]),
            backward=pd.Series([True, False]),
            weights=pd.Series([2.0, 3.0]),
        )
        dist = g.shortest_distances(_make_pairs([(1, 0), (0, 2), (2, 0)]))
        assert dist["distance"].to_dict() == {
            (1, 0): 2.0,
            (0, 2): 5.0,
            (2, 0): np.inf,
        }

    def test_directed_reverse_weights(self):
        g = PandasGraph(
            pd.Series([0]),
            pd.Series([1]),
            forward=pd.Series([True]),
            backward=pd.Series([True]),
            weights=pd.Series([2.0]),
            reverse_weights=pd.Series([7.0]),
        )
        dist = g.shortest_distances(_make_pairs([(0, 1), (1, 0)]))
        assert dist["distance"].to_dict() == {(0, 1): 2.0, (1, 0): 7.0}

    def test_reverse_weights_need_weights(self):
        with pytest.raises(ValueError, match="needs weights"):
            PandasGraph(
                pd.Series([0]), pd.Series([1]), reverse_weights=pd.Series([1.0])
            )


# -------------------------------------------------------------------------------------
# graph_with_mask, pair index names


class TestGraphWithMask:
    @pytest.fixture
    def df(self):
        return pd.DataFrame(
            {
                "s": [0, 1, 2, 3],
                "t": [1, 2, 3, 4],
                "fwd": [True, True, True, True],
                "bwd": [True, False, True, True],
                "w": [1.0, 2.0, 3.0, 4.0],
                "keep": [True, True, True, False],
            }
        )

    def test_columns(self, df):
        from pandasgraph import graph_with_mask

        g = graph_with_mask(df, "s", "t", "fwd", "bwd", weights="w")
        assert g.directed and g.weighted
        dist = g.shortest_distances(_make_pairs([(0, 2), (2, 0)]))
        assert dist["distance"].to_dict() == {(0, 2): 3.0, (2, 0): np.inf}

    def test_mask(self, df):
        from pandasgraph import graph_with_mask

        g = graph_with_mask(df, "s", "t", mask=df["keep"])
        assert set(g.nodes) == {0, 1, 2, 3}

    def test_missing_column(self, df):
        from pandasgraph import graph_with_mask

        with pytest.raises(ValueError, match="not found"):
            graph_with_mask(df, "s", "t", weights="length")


class TestPairIndexNames:
    def test_any_level_names(self, chain_undirected):
        """Pairs are read by level position, their names are kept."""
        idx = pd.MultiIndex.from_tuples([(0, 3), (0, 1), (2, 3)], names=["o", "d"])
        pairs = pd.Series(np.inf, index=idx)
        dist = chain_undirected.shortest_distances(pairs)
        assert dist.index.names == ["o", "d"]
        assert dist["distance"].to_dict() == {(0, 3): 3.0, (0, 1): 1.0, (2, 3): 1.0}
        paths = chain_undirected.shortest_paths(pd.Series(2.0, index=idx), limit=True)
        assert sorted(paths.index) == [(0, 1), (2, 3)]


# -------------------------------------------------------------------------------------
# Pairs without padding: duplicates, order, chunks, path type


@pytest.fixture
def grid_graph():
    """Weighted 6 x 6 grid, node ids 0..35."""
    k = 6
    ids = np.arange(k * k).reshape(k, k)
    s = np.r_[ids[:, :-1].ravel(), ids[:-1, :].ravel()]
    t = np.r_[ids[:, 1:].ravel(), ids[1:, :].ravel()]
    w = np.random.default_rng(0).uniform(1, 10, len(s))
    return PandasGraph(pd.Series(s), pd.Series(t), weights=pd.Series(w))


def _uneven_pairs():
    """One source with many targets, others with one: padding was costly."""
    src = [0] * 20 + [7, 13, 35, 35, 22]
    tgt = list(range(1, 21)) + [7, 0, 0, 1, 30]
    return pd.Series(
        np.linspace(5, 30, len(src)),
        index=pd.MultiIndex.from_arrays([src, tgt], names=["source", "target"]),
    )


class TestPairsWithoutPadding:
    @pytest.mark.parametrize("method", ["shortest_paths", "shortest_distances"])
    def test_duplicated_pairs(self, chain_undirected, method):
        """Each input pair gives one row, with its own value."""
        idx = pd.MultiIndex.from_tuples(
            [(0, 3), (0, 3), (0, 3), (0, 1)], names=["source", "target"]
        )
        pairs = pd.Series([5.0, 6.0, 7.0, 9.0], index=idx)
        res = getattr(chain_undirected, method)(pairs)
        assert list(res.index) == list(idx)
        assert res["base_distance"].tolist() == [5.0, 6.0, 7.0, 9.0]
        assert res["distance"].tolist() == [3.0, 3.0, 3.0, 1.0]

    @pytest.mark.parametrize("method", ["shortest_paths", "shortest_distances"])
    def test_duplicated_pairs_own_limits(self, chain_undirected, method):
        """limit=True: each copy of a pair is kept or dropped by its own value."""
        idx = pd.MultiIndex.from_tuples(
            [(0, 3), (0, 3), (0, 3), (0, 1), (2, 0)], names=["source", "target"]
        )
        pairs = pd.Series([2.0, 3.0, 7.0, 9.0, 1.0], index=idx)
        res = getattr(chain_undirected, method)(pairs, limit=True)
        assert list(res.index) == [(0, 3), (0, 3), (0, 1)]
        assert res["base_distance"].tolist() == [3.0, 7.0, 9.0]

    @pytest.mark.parametrize("method", ["shortest_paths", "shortest_distances"])
    def test_input_order(self, grid_graph, method):
        pairs = _uneven_pairs()
        res = getattr(grid_graph, method)(pairs)
        assert list(res.index) == list(pairs.index)

    def test_uneven_paths_match_distances(self, grid_graph):
        pairs = _uneven_pairs()
        paths = grid_graph.shortest_paths(pairs)
        dist = grid_graph.shortest_distances(pairs)
        assert np.allclose(paths["distance"], dist["distance"])
        weights = {}
        for s, t, w in zip(
            *[grid_graph.edges()[c] for c in ("source", "target")],
            grid_graph.G.data,
            strict=True,
        ):
            weights[(s, t)] = weights[(t, s)] = w
        for (source, target), row in paths.iterrows():
            path = list(row["path"])
            assert path[0] == source and path[-1] == target
            length = sum(weights[e] for e in zip(path[:-1], path[1:], strict=True))
            assert np.isclose(length, row["distance"])

    def test_path_dtype(self, chain_undirected):
        paths = chain_undirected.shortest_paths(_make_pairs([(0, 3)]))
        assert paths["path"].dtype == pd.ArrowDtype(pa.list_(pa.int64()))
        assert paths["path"].list.len().tolist() == [4]

    def test_empty_pairs(self, chain_undirected):
        idx = pd.MultiIndex.from_arrays([[], []], names=["source", "target"])
        pairs = pd.Series([], index=idx, dtype=float)
        assert len(chain_undirected.shortest_paths(pairs)) == 0
        assert len(chain_undirected.shortest_distances(pairs)) == 0


class TestChunks:
    @pytest.mark.parametrize("chunk_size", [1, 2, 3, 100])
    @pytest.mark.parametrize("limit", [False, 12.0, True])
    def test_same_results(self, grid_graph, chunk_size, limit):
        pairs = _uneven_pairs()
        for method in ("shortest_distances", "shortest_paths"):
            ref = getattr(grid_graph, method)(pairs, limit=limit).sort_index()
            res = getattr(grid_graph, method)(
                pairs, limit=limit, chunk_size=chunk_size
            ).sort_index()
            assert list(res.index) == list(ref.index)
            assert np.allclose(res["distance"], ref["distance"])
            if method == "shortest_paths":
                assert res["path"].tolist() == ref["path"].tolist()

    @pytest.mark.parametrize("chunk_size", [1, 2, 100])
    def test_isochrones(self, sparse_ids, chunk_size):
        starts = _starts({10: 3.5, 60: 1, 40: 2})
        for limit in (False, 3, True):
            ref = sparse_ids.isochrones(starts, limit=limit).sort_index()
            res = sparse_ids.isochrones(
                starts, limit=limit, chunk_size=chunk_size
            ).sort_index()
            assert res.to_dict() == ref.to_dict()

    def test_multigraph_paths(self):
        g = PandasGraph(
            pd.Series([0, 0, 1, 2]),
            pd.Series([1, 1, 2, 3]),
            weights=pd.Series([2.0, 1.0, 1.0, 1.0]),
        )
        pairs = _make_pairs([(0, 3), (3, 0), (1, 0)])
        for chunk_size in (1, None):
            res = g.shortest_paths(pairs, chunk_size=chunk_size)
            assert res["path"].tolist() == [[0, 1, 2, 3], [3, 2, 1, 0], [1, 0]]
            assert res["distance"].tolist() == [3.0, 3.0, 1.0]

    def test_invalid_chunk_size(self, chain_undirected):
        with pytest.raises(ValueError, match="chunk_size"):
            chain_undirected.shortest_distances(_make_pairs([(0, 3)]), chunk_size=0)


# -------------------------------------------------------------------------------------
# Input validation


def _chain(**kwargs) -> PandasGraph:
    """0 - 1 - 2 - 3"""
    return PandasGraph(pd.Series([0, 1, 2]), pd.Series([1, 2, 3]), **kwargs)


def _arcs(g: PandasGraph) -> list:
    return sorted(map(tuple, g.edges().to_numpy().tolist()))


class TestWeightValidation:
    def test_negative_weight(self):
        with pytest.raises(ValueError, match="non-negative"):
            _chain(weights=pd.Series([1.0, -5.0, 1.0]))

    def test_negative_reverse_weight(self):
        with pytest.raises(ValueError, match="non-negative"):
            _chain(
                forward=pd.Series([True] * 3),
                backward=pd.Series([True] * 3),
                weights=pd.Series([1.0] * 3),
                reverse_weights=pd.Series([1.0, -1.0, 1.0]),
            )

    def test_negative_weight_of_unused_arc(self):
        # a one-way edge may have any reverse weight, as with NaN
        g = _chain(
            forward=pd.Series([True] * 3),
            backward=pd.Series([False] * 3),
            weights=pd.Series([1.0] * 3),
            reverse_weights=pd.Series([-1.0] * 3),
        )
        assert g.reach(pd.Series(0.0, index=[0])).tolist() == [0.0, 1.0, 2.0, 3.0]

    def test_zero_weight(self):
        g = _chain(weights=pd.Series([0.0, 1.0, 0.0]))
        assert g.reach(pd.Series(0.0, index=[0])).tolist() == [0.0, 0.0, 1.0, 1.0]


class TestDirectionValidation:
    @pytest.mark.parametrize("given", ["forward", "backward"])
    def test_one_direction_only(self, given):
        with pytest.raises(ValueError, match="both forward and backward"):
            _chain(**{given: pd.Series([True] * 3)})

    def test_integer_directions(self):
        ints = _chain(forward=pd.Series([1, 0, 1]), backward=pd.Series([0, 0, 1]))
        bools = _chain(
            forward=pd.Series([True, False, True]),
            backward=pd.Series([False, False, True]),
        )
        assert _arcs(ints) == _arcs(bools) == [(0, 1), (2, 3), (3, 2)]

    def test_missing_directions_are_false(self):
        g = _chain(
            forward=pd.Series([True, pd.NA, True], dtype="boolean"),
            backward=pd.Series([None, None, True], dtype=object),
        )
        assert _arcs(g) == [(0, 1), (2, 3), (3, 2)]

    def test_text_directions(self):
        with pytest.raises(ValueError, match="forward must be booleans"):
            _chain(forward=pd.Series(["yes"] * 3), backward=pd.Series([True] * 3))


class TestIndexAlignment:
    def test_index_in_another_order(self):
        sources = pd.Series([0, 1, 2], index=[10, 11, 12])
        targets = pd.Series([3, 2, 1], index=[12, 11, 10])
        weights = pd.Series([5.0, 1.0, 2.0], index=[12, 10, 11])
        g = PandasGraph(sources, targets, weights=weights)
        expected = _chain(weights=pd.Series([1.0, 2.0, 5.0]))
        np.testing.assert_array_equal(g.G.toarray(), expected.G.toarray())

    def test_other_index(self):
        sources = pd.Series([0, 1, 2], index=[10, 11, 12])
        with pytest.raises(ValueError, match="weights must have the index of sources"):
            PandasGraph(
                sources,
                pd.Series([1, 2, 3], index=[10, 11, 12]),
                weights=pd.Series([1.0, 2.0, 3.0]),
            )

    def test_duplicated_index_must_be_equal(self):
        sources = pd.Series([0, 1], index=[5, 5])
        with pytest.raises(ValueError, match="targets must have the index"):
            PandasGraph(sources, pd.Series([1, 2], index=[6, 6]))

    def test_arrays_by_position(self):
        sources = pd.Series([0, 1, 2], index=[10, 11, 12])
        g = PandasGraph(
            sources,
            np.array([1, 2, 3]),
            forward=np.array([True, True, True]),
            backward=[False, False, True],
            weights=np.array([1.0, 2.0, 5.0]),
        )
        assert _arcs(g) == [(0, 1), (1, 2), (2, 3), (3, 2)]

    def test_array_length(self):
        with pytest.raises(ValueError, match="same length"):
            _chain(weights=np.array([1.0, 2.0]))


class TestIdValidation:
    def test_float_ids(self):
        g = PandasGraph(pd.Series([0.5, 1.5]), pd.Series([1.5, 2.5]))
        assert g.nodes.tolist() == [0.5, 1.5, 2.5]

    def test_missing_float_ids(self):
        with pytest.raises(ValueError, match="targets has NA"):
            PandasGraph(pd.Series([0.0, 1.0]), pd.Series([1.0, np.nan]))

    def test_missing_ids(self):
        with pytest.raises(ValueError, match="sources has NA"):
            PandasGraph(pd.Series([0, None], dtype="Int64"), pd.Series([1, 2]))

    @pytest.mark.parametrize("dtype", ["Int64", "int64[pyarrow]", "uint32"])
    def test_other_integer_dtypes(self, dtype):
        g = PandasGraph(pd.Series([0, 1], dtype=dtype), pd.Series([1, 2], dtype=dtype))
        assert g.nodes.tolist() == [0, 1, 2]

    def test_empty_graph(self):
        with pytest.raises(ValueError, match="at least one arc"):
            PandasGraph(pd.Series([], dtype="int64"), pd.Series([], dtype="int64"))

    def test_no_arc_to_travel(self):
        with pytest.raises(ValueError, match="at least one arc"):
            _chain(forward=pd.Series([False] * 3), backward=pd.Series([False] * 3))

    @pytest.mark.parametrize(
        "ids", [pd.Index([1, 3]), (1, 3), pd.Series([1, 3], dtype="Int64")]
    )
    def test_to_internal_types(self, ids):
        g = _chain()
        assert g.to_external(g.to_internal(ids)).tolist() == [1, 3]

    def test_to_internal_empty(self):
        assert _chain().to_internal([]).dtype == np.int64

    def test_to_internal_floats(self):
        # integer values match the integer ids, others are not nodes
        assert _chain().to_internal(np.array([1.0])).tolist() == [1]
        with pytest.raises(ValueError, match="not in graph"):
            _chain().to_internal(np.array([1.5]))


class TestLimitValidation:
    def test_reach_true(self):
        with pytest.raises(ValueError, match="limit must be False or a non-negative"):
            _chain().reach(pd.Series(0.0, index=[0]), limit=True)

    def test_pairs_message(self):
        with pytest.raises(ValueError, match="limit must be False, True or"):
            _chain().shortest_distances(_make_pairs([(0, 3)]), limit="3")

    @pytest.mark.parametrize("limit", [-1, np.nan])
    def test_negative_or_nan(self, limit):
        with pytest.raises(ValueError, match="non-negative"):
            _chain().reach(pd.Series(0.0, index=[0]), limit=limit)
