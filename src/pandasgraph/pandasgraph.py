import numpy as np
import pandas as pd
import pyarrow as pa
import scipy.sparse as ss
import scipy.sparse.csgraph as sc

from pandasgraph.utils import csr_to_source_target


def _optional_column(
    df: pd.DataFrame, col: str | None, mask: pd.Series | None = None
) -> pd.Series | None:

    if col is None:
        return None
    if col not in df.columns:
        raise ValueError(f"Column {col} not found in DataFrame.")
    if mask is not None:
        return df.loc[mask, col]
    return df[col]


def graph_with_mask(
    df: pd.DataFrame,
    source: str,
    target: str,
    forward: str | None = None,
    backward: str | None = None,
    weights: str | None = None,
    reverse_weights: str | None = None,
    mask: pd.Series | None = None,
) -> "PandasGraph":
    """Create a PandasGraph from the columns of df, named by the other
    arguments, keeping only the rows selected by the boolean mask"""

    return PandasGraph(
        _optional_column(df, source, mask),
        _optional_column(df, target, mask),
        _optional_column(df, forward, mask),
        _optional_column(df, backward, mask),
        _optional_column(df, weights, mask),
        _optional_column(df, reverse_weights, mask),
    )


class PandasGraph:
    """A scipy sparse graph built from pandas Series of edges, with results
    indexed by node ids

    Attributes :
        G : scipy sparse array of the graph, indexed by internal node indices
        nodes : pd.Series of node ids
        directed : if graph is directed
        weighted : if graph has weights
        multigraph : if duplicated source-target arcs exist
    """

    def __init__(
        self,
        sources: pd.Series,
        targets: pd.Series,
        forward: pd.Series | None = None,
        backward: pd.Series | None = None,
        weights: pd.Series | None = None,
        reverse_weights: pd.Series | None = None,
    ):
        """Create a PandasGraph instance, all Series must have the same length
        Arguments :
            - sources : pd.Series of integers, as node id values
            - targets : pd.Series of integers, as node id values
            - forward, backward : Optional Series of booleans, true if the arc
              can be travelled from source to target, and from target to
              source. If either is None, the graph is undirected
            - weights : Optional Series of numbers, cost of forward arcs. If
              None, the graph is unweighted and every arc costs 1
            - reverse_weights : Optional Series of numbers, cost of backward
              arcs. If None, backward arcs cost their weights
        """

        # test identical length of 4 Series
        if len(sources) != len(targets):
            raise ValueError("Sources and targets must have same length")
        if weights is not None and len(sources) != len(weights):
            raise ValueError("Sources and weights must have same length")
        if forward is not None and len(sources) != len(forward):
            raise ValueError("Sources and forward Series must have same length")
        if backward is not None and len(sources) != len(backward):
            raise ValueError("Sources and backward Series must have same length")
        if reverse_weights is not None and len(sources) != len(reverse_weights):
            raise ValueError("Sources and reverse_weights Series must have same length")
        if reverse_weights is not None and weights is None:
            raise ValueError("reverse_weights needs weights")
        # the internal map is indexed by node ids: a negative id would wrap
        # around to the last nodes
        if (sources < 0).any() or (targets < 0).any():
            raise ValueError("Node ids must be non-negative integers")

        self.weighted = weights is not None
        self.directed = forward is not None and backward is not None

        # unweighted: every arc costs 1, so that the dummy arcs of a multigraph
        # can cost 0
        if weights is None:
            weights = pd.Series(1.0, index=sources.index)
        if reverse_weights is None:
            reverse_weights = weights

        # duplicated by direction if directed
        _s, _t, _w = self._expand_bidi(
            sources, targets, forward, backward, reverse_weights, weights
        )

        # convert multigraph to monograph and dummy nodes
        _s, _t, _w, multi = self._expand_multi(_s, _t, _w)
        self.multigraph = multi is not None
        self._multinodes = multi

        # create mappings from and to internal arrays

        self._external_map = self._make_external_map(_s, _t)
        self._internal_map = self._make_internal_map(self._external_map)

        rows = self.to_internal(_s)
        cols = self.to_internal(_t)
        data = _w.to_numpy(dtype=np.float64)

        s = max(rows.max(), cols.max()) + 1
        self.G = ss.csr_array((data, (rows, cols)), shape=(s, s))

    def _expand_bidi(
        self, sources, targets, forward, backward, reverse_weights, weights
    ):
        """Expand a directed graph to one arc per direction, return sources,
        targets and weights Series"""

        if not self.directed:
            return sources, targets, weights

        _source = self._expand(sources, targets, forward, backward)
        _target = self._expand(targets, sources, forward, backward)
        _weight = self._expand(weights, reverse_weights, forward, backward)
        return _source, _target, _weight

    @staticmethod
    def _expand(df, reverse_df, forward, backward):
        fwd_df = df.loc[forward]
        bwd_df = reverse_df.loc[backward]
        return pd.concat([fwd_df, bwd_df], axis=0, ignore_index=True)

    @staticmethod
    def _expand_multi(sources, targets, weights):
        """
        Expand multigraph to mono graph by adding nodes on duplicated sources-targets

        Source-(weight)Target arc -> Source-(0)-Dummy-(weight)-Target
        Dummy is different for each duplicated arc

        Returns:
            - new sources, targets and weights Series
            - dummy Series mapping dummy node ids as index to their source
              node ids, None if no duplicates
        """

        max_id = max(sources.max(), targets.max()) + 1

        # find duplicated pairs
        pairs = pd.DataFrame({"_s": sources, "_t": targets, "_w": weights})

        # split duplicated and non duplicated pairs
        mask = pairs[["_s", "_t"]].duplicated(keep=False)
        if not mask.any():
            return sources, targets, weights, None

        dup = pairs.loc[mask].copy()
        pairs = pairs.loc[~mask].copy()

        new_ids = np.arange(max_id, max_id + len(dup))
        start = dup.copy()
        start["_t"] = new_ids
        start["_w"] = 0

        dup["_s"] = new_ids

        dummies = pd.Series(data=start["_s"].values, index=new_ids)

        results = pd.concat([pairs, start, dup], ignore_index=True)
        return results["_s"], results["_t"], results["_w"], dummies

    @staticmethod
    def _make_external_map(source: pd.Series, target: pd.Series) -> np.ndarray:
        """Return a numpy array mapping from external node ids to internal ids"""
        _nodes = pd.concat([source, target], axis=0, ignore_index=True)
        _nodes = _nodes.drop_duplicates(ignore_index=True)
        return _nodes.to_numpy()

    @staticmethod
    def _make_internal_map(external_map: np.ndarray) -> np.ndarray:
        """Return an array of internal indices indexed by node ids, -1 for ids
        that are not nodes"""
        arr = np.full(np.max(external_map) + 1, -1)
        arr[external_map] = np.arange(len(external_map))
        return arr

    @staticmethod
    def _as_array(ids) -> np.ndarray:
        if isinstance(ids, np.ndarray):
            return ids
        if isinstance(ids, list):
            return np.array(ids)
        if isinstance(ids, pd.Series):
            return ids.to_numpy()

        raise ValueError("ids must be a list, a Series or an array")

    @classmethod
    def _map_ids(cls, ids, mapper):
        if ids is None:
            return ids
        return np.take(mapper, cls._as_array(ids))

    def to_internal(self, ids: pd.Series | np.ndarray | list | None) -> np.ndarray:
        """Convert node ids to np.array of internal indices.

        Raise a ValueError if an id is not a node of the graph."""
        if ids is None:
            return ids

        arr = self._as_array(ids)
        # ids out of the internal map, or mapped to -1, are not in the graph
        known = (arr >= 0) & (arr < len(self._internal_map))
        known[known] = self._internal_map[arr[known]] >= 0
        if not known.all():
            unknown = pd.unique(arr[~known])[:5]
            raise ValueError(f"Nodes not in graph: {unknown.tolist()}")

        return np.take(self._internal_map, arr)

    def to_external(
        self, ids: pd.Series | np.ndarray | list | None, guard=None
    ) -> np.ndarray:
        """Convert internal indices to node ids, keeping guard values unchanged"""

        if ids is None:
            return ids

        if guard is None:
            return self._map_ids(ids, self._external_map)

        # Replace guard sentinel with a valid index before mapping, then restore it
        ids_arr = ids if isinstance(ids, np.ndarray) else np.asarray(ids)
        mask = ids_arr == guard
        safe = np.where(mask, 0, ids_arr)
        res = np.take(self._external_map, safe)
        res[mask] = guard
        return res

    def _node_series(self, values: np.ndarray) -> pd.Series:
        """Return a Series of values given for all internal nodes, with node
        ids as index"""
        df = pd.Series(data=values, index=self._external_map)

        # drop multinodes
        if not self.multigraph:
            return df

        return df.loc[df.index < self._multinodes.index.min()]

    # ----------------------------------------------------------------------------------
    # Graph properties

    @property
    def nodes(self):
        """Return a Series of nodes, index by internal index, values are external ids"""
        df = pd.Series(self._external_map)

        # drop multinodes
        if not self.multigraph:
            return df

        return df.loc[df < self._multinodes.index.min()]

    def edges(self, source_name="source", target_name="target"):
        """Return a DataFrame of source / target pairs, one per arc: both
        directions of a two-way edge in a directed graph"""
        _source, _target = csr_to_source_target(self.G)

        df = pd.DataFrame(
            {
                source_name: self.to_external(_source),
                target_name: self.to_external(_target),
            }
        )

        # drop multinodes
        if not self.multigraph:
            return df

        # drop edges with target in multinodes index
        min_id = self._multinodes.index.min()
        df = df.loc[df[target_name] < min_id]

        # replace source values of multinodes
        df[source_name] = df[source_name].replace(to_replace=self._multinodes)

        return df

    def degree(self) -> pd.Series:
        """Return a Series with node id as index, number connections per node"""
        inn, out = self._csr_degrees()
        return self._node_series(inn + out)

    def _csr_degrees(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (in_degree, out_degree) as dense arrays over all internal nodes.

        Uses the CSR structure directly: out-degree = row lengths (indptr diff),
        in-degree = column-index histogram (bincount). Both are O(nnz) and avoid
        the O(nnz log nnz) np.unique used by the old csr_to_source_target path.
        """
        n = self.G.shape[0]
        out = np.diff(self.G.indptr)
        inn = np.bincount(self.G.indices, minlength=n)
        return inn, out

    def in_out_degree(self) -> tuple[pd.Series, pd.Series]:
        """Return a tuple of in and out degrees, Series with node id as index.

        In an undirected graph, each edge is counted once, from its source to
        its target."""
        inn, out = self._csr_degrees()
        return self._node_series(inn), self._node_series(out)

    def in_degree(self) -> pd.Series:
        """Return a Series with node id as index, number of arcs ending at
        each node"""
        inn, _ = self._csr_degrees()
        return self._node_series(inn)

    def out_degree(self) -> pd.Series:
        """Return a Series with node id as index, number of arcs starting at
        each node"""
        _, out = self._csr_degrees()
        return self._node_series(out)

    def deadends(self) -> np.ndarray:
        """Return array of deadend nodes :
        - if non directed, degree = 1
        - else: total degree (in + out) equals 1 (pure source or pure sink)"""

        if not self.directed:
            deg = self.degree()
            return deg.loc[deg == 1].index.values

        in_deg, out_deg = self.in_out_degree()
        total = in_deg + out_deg
        return total.loc[total == 1].index.values

    # ----------------------------------------------------------------------------------
    # Algorithms
    # Connected components

    def components(self) -> pd.Series:
        """Return a Series of weakly connected component ids, node id as index"""
        _, comp = sc.connected_components(
            self.G, self.directed, connection="weak", return_labels=True
        )
        return self._node_series(values=comp).sort_index()

    def component_border_nodes(self, components: pd.Series | None = None) -> pd.Series:
        """Return a Series with list of border nodes with component id as index"""

        if components is None:
            _comp = self.components()
        else:
            _comp = components
        _comp = _comp.to_frame("comp_id")
        _comp.index.name = "node_id"
        _comp = _comp.loc[self.deadends()].reset_index()

        return _comp.groupby("comp_id").agg(list)

    # ----------------------------------------------------------------------------------
    # Dijkstra

    # memory used at once by the results of dijkstra: one row of distances, and
    # of predecessors for paths, per source of a chunk
    _CHUNK_BYTES = 256 * 2**20

    def _chunk_size(self, chunk_size: int | None, row_bytes: int) -> int:
        """Number of sources computed at once: chunk_size, or as many as fit
        in _CHUNK_BYTES with row_bytes per node of a source's row"""
        if chunk_size is None:
            return max(1, self._CHUNK_BYTES // (self.G.shape[0] * row_bytes))
        if chunk_size < 1:
            raise ValueError("chunk_size must be at least 1")
        return int(chunk_size)

    def _pair_chunks(self, pairs: pd.Series, chunk_size: int):
        """Split pairs by chunks of their sources, without padding: the first
        index level is the source, the second the target.

        Yields, for each chunk, a tuple of:
            the internal indices of the chunk's sources
            the positions of the chunk's pairs in pairs
            the row of each pair's source in the chunk
            the internal index of each pair's target
        """
        if len(pairs) == 0:
            return

        codes, sources = pd.factorize(pairs.index.get_level_values(0).to_numpy())
        sources = self.to_internal(np.asarray(sources))
        targets = self.to_internal(pairs.index.get_level_values(1).to_numpy())

        # pairs ordered by source: a chunk of sources is a slice of order
        order = np.argsort(codes, kind="stable")
        starts = np.arange(0, len(sources), chunk_size)
        bounds = np.searchsorted(codes[order], np.r_[starts, len(sources)])

        for k, start in enumerate(starts):
            pos = order[bounds[k] : bounds[k + 1]]
            yield (
                sources[start : start + chunk_size],
                pos,
                codes[pos] - start,
                targets[pos],
            )

    def _dijkstra(self, sources: np.ndarray, limit: float, predecessors: bool):
        """Distances, and predecessors if asked, from sources: one row each"""
        res = sc.dijkstra(
            self.G,
            directed=self.directed,
            indices=sources,
            limit=limit,
            return_predecessors=predecessors,
        )
        if predecessors:
            return np.atleast_2d(res[0]), np.atleast_2d(res[1])
        return np.atleast_2d(res)

    @staticmethod
    def _walk_paths(
        predecessors: np.ndarray, rows: np.ndarray, targets: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray]:
        """Paths from the sources of rows to targets, from the predecessors.

        Only the paths not finished yet are walked back at each step: the work
        is the total number of nodes of the paths.

        Returns the internal indices of the nodes of all paths, each path from
        its source to its target, and the number of nodes of each path.
        """
        n = len(targets)
        # pair ids and steps fit in int32 below 2**31 pairs
        id_type = np.int32 if n < 2**31 else np.int64
        active, current = np.arange(n, dtype=id_type), targets
        pair_ids, nodes = [active], [current]
        while True:
            previous = predecessors[rows[active], current]
            # scipy marks the source, and nodes out of reach, with -9999
            walking = previous >= 0
            active, current = active[walking], previous[walking]
            if active.size == 0:
                break
            pair_ids.append(active)
            nodes.append(current)

        # steps run from target to source: place each node from the end
        step = np.repeat(np.arange(len(nodes), dtype=id_type), [len(a) for a in nodes])
        pair_id = np.concatenate(pair_ids)
        node = np.concatenate(nodes)
        counts = np.bincount(pair_id, minlength=n)
        starts = np.cumsum(counts) - counts
        flat = np.empty(len(node), dtype=node.dtype)
        flat[starts[pair_id] + counts[pair_id] - 1 - step] = node
        return flat, counts

    @staticmethod
    def _list_array(values: np.ndarray, counts: np.ndarray) -> pa.Array:
        """A pyarrow list array of values, split in lists of counts items"""
        offsets = np.zeros(len(counts) + 1, dtype=np.int64)
        np.cumsum(counts, out=offsets[1:])
        values = pa.array(values, type=pa.int64())
        if offsets[-1] < 2**31:
            return pa.ListArray.from_arrays(offsets.astype(np.int32), values)
        return pa.LargeListArray.from_arrays(offsets, values)

    @staticmethod
    def _limit(limit: bool | float) -> float:
        """Maximum distance of a limit that is False (no limit) or a number"""
        if limit is False:
            return np.inf
        if isinstance(limit, (int, float, np.integer, np.floating)) and not isinstance(
            limit, bool
        ):
            return float(limit)
        raise ValueError("limit must be False, True or a number")

    @staticmethod
    def _filter_limit(df: pd.DataFrame, limit: float, per_pair: bool) -> pd.DataFrame:
        """Drop the pairs further apart than their limit.

        If per_pair, each pair's base_distance is its own limit, otherwise
        limit is the same for every pair."""
        if per_pair:
            return df.loc[df.distance <= df.base_distance]
        if np.isfinite(limit):
            return df.loc[df.distance <= limit]
        return df

    @staticmethod
    def _limit_bins(pairs: pd.Series) -> pd.DataFrame:
        """Pairs as a _values column, and a _bin column grouping the sources
        with similar maximum distances, so that dijkstra stops early for the
        sources with a small maximum"""
        res = pairs.to_frame("_values")
        maxima = pairs.groupby(level=0, sort=False).max()
        bins = pd.cut(maxima, min(25, len(maxima)))
        res["_bin"] = bins.reindex(index=res.index, level=0)
        return res

    def _base_shortest_paths(
        self,
        pairs: pd.Series,
        limit: float = np.inf,
        per_pair: bool = False,
        chunk_size: int | None = None,
    ) -> pd.DataFrame:
        values = pairs.to_numpy()
        # distances and predecessors: 8 + 4 bytes per node of a source's row
        size = self._chunk_size(chunk_size, 12)
        min_dummy = self._multinodes.index.min() if self.multigraph else None

        positions, distances, nodes, counts = [], [], [], []
        for sources, pos, rows, targets in self._pair_chunks(pairs, size):
            dist, pred = self._dijkstra(sources, limit, predecessors=True)
            d = dist[rows, targets]

            # walk back only the pairs that are kept
            keep = np.isfinite(d)
            if per_pair:
                keep &= d <= values[pos]
            pos, rows, targets, d = pos[keep], rows[keep], targets[keep], d[keep]

            path, count = self._walk_paths(pred, rows, targets)
            path = self.to_external(path)
            if self.multigraph:
                # drop the dummy nodes of parallel edges
                pair_id = np.repeat(np.arange(len(count)), count)
                real = path < min_dummy
                path = path[real]
                count = np.bincount(pair_id[real], minlength=len(count))

            positions.append(pos)
            distances.append(d)
            nodes.append(path)
            counts.append(count)
            # free the chunk's matrices before computing the next ones
            del dist, pred

        pos = np.concatenate(positions) if positions else np.zeros(0, np.int64)
        order = np.argsort(pos, kind="stable")
        pos = pos[order]
        paths = self._list_array(
            np.concatenate(nodes) if nodes else np.zeros(0, np.int64),
            np.concatenate(counts) if counts else np.zeros(0, np.int64),
        ).take(pa.array(order))

        index = pairs.index[pos]
        return pd.DataFrame(
            {
                "distance": np.concatenate(distances)[order] if distances else [],
                "path": pd.Series(pd.arrays.ArrowExtensionArray(paths), index=index),
                "base_distance": values[pos],
            },
            index=index,
        )

    def shortest_paths(
        self,
        pairs: pd.Series,
        limit: bool | float = False,
        chunk_size: int | None = None,
    ) -> pd.DataFrame:
        """Return a DataFrame of distances and paths between pairs of nodes

        Arguments:
            pairs : Series with a MultiIndex of node ids, sources on the first
                level and targets on the second, values are distances
            limit : False for no limit, a number for the same maximum distance
                for every pair, True to use each pair's value as its maximum
            chunk_size : number of sources computed at once, by default as
                many as fit in 256 MiB

        Returns:
            DataFrame with the index of the pairs kept, in their order, with
            columns distance, path as a pyarrow list of node ids from source to
            target, and base_distance as the pair's value. Pairs without a
            path, or further apart than their limit, are dropped"""

        if not (isinstance(limit, bool) and limit):
            return self._base_shortest_paths(
                pairs, self._limit(limit), chunk_size=chunk_size
            )

        res = self._limit_bins(pairs)
        results = [
            self._base_shortest_paths(
                group["_values"],
                limit=name.right,
                per_pair=True,
                chunk_size=chunk_size,
            )
            for name, group in res.groupby("_bin", sort=False)
        ]
        return pd.concat(results)

    def _base_shortest_distances(
        self,
        pairs: pd.Series,
        limit: float = np.inf,
        per_pair: bool = False,
        chunk_size: int | None = None,
    ) -> pd.DataFrame:
        # distances: 8 bytes per node of a source's row
        size = self._chunk_size(chunk_size, 8)
        distance = np.full(len(pairs), np.inf)
        for sources, pos, rows, targets in self._pair_chunks(pairs, size):
            dist = self._dijkstra(sources, limit, predecessors=False)
            distance[pos] = dist[rows, targets]
            # free the chunk's matrix before computing the next one
            del dist

        df = pd.DataFrame(
            {"distance": distance, "base_distance": pairs.to_numpy()},
            index=pairs.index,
        )
        return self._filter_limit(df, limit, per_pair)

    def shortest_distances(
        self,
        pairs: pd.Series,
        limit: bool | float = False,
        chunk_size: int | None = None,
    ) -> pd.DataFrame:
        """Return a DataFrame of distances between pairs of start and end nodes

        Arguments:
            pairs : Series with a MultiIndex of node ids, sources on the first
                level and targets on the second, values are distances
            limit : False for no limit, a number for the same maximum distance
                for every pair, True to use each pair's value as its maximum
            chunk_size : number of sources computed at once, by default as
                many as fit in 256 MiB

        Returns:
            DataFrame with the index of the pairs, in their order, with columns
            distance and base_distance as the pair's value. Without limit,
            pairs without a path have an inf distance; with a limit, pairs
            further apart are dropped"""

        if not (isinstance(limit, bool) and limit):
            return self._base_shortest_distances(
                pairs, self._limit(limit), chunk_size=chunk_size
            )

        res = self._limit_bins(pairs)
        results = [
            self._base_shortest_distances(
                group["_values"],
                limit=name.right,
                per_pair=True,
                chunk_size=chunk_size,
            )
            for name, group in res.groupby("_bin", sort=False)
        ]
        return pd.concat(results)

    def _base_isochrones(
        self,
        starts: pd.Series,
        limit: float,
        per_start: bool,
        chunk_size: int | None = None,
    ) -> pd.Series:
        """Distances from starts to the nodes reached within limit.

        If per_start, each start's value is also its own maximum distance.
        """
        start_ids = starts.index.to_numpy()
        internal = self.to_internal(start_ids)
        maxima = starts.to_numpy()
        size = self._chunk_size(chunk_size, 8)

        rows, cols, distances = [], [], []
        for start in range(0, len(internal), size):
            dist = self._dijkstra(
                internal[start : start + size], limit, predecessors=False
            )
            if per_start:
                dist[dist > maxima[start : start + size].reshape(-1, 1)] = np.inf
            r, c = np.nonzero(np.isfinite(dist))
            rows.append(r + start)
            cols.append(c)
            distances.append(dist[r, c])
            # free the chunk's matrix before computing the next one
            del dist

        empty = np.zeros(0, np.int64)
        rows = np.concatenate(rows) if rows else empty
        cols = np.concatenate(cols) if cols else empty
        targets = self.to_external(cols)
        df = pd.Series(
            np.concatenate(distances) if distances else np.zeros(0),
            index=pd.MultiIndex.from_arrays(
                [start_ids[rows], targets], names=["source", "target"]
            ),
        )

        # drop multigraph dummy nodes
        if self.multigraph:
            df = df.loc[targets < self._multinodes.index.min()]
        return df

    def isochrones(
        self,
        starts: pd.Series,
        limit: bool | float = False,
        chunk_size: int | None = None,
    ) -> pd.Series:
        """Distances from start nodes to every node they reach.

        Arguments:
            starts : Series with start node ids as index, values are maximum distances
            limit : False for no limit, a number for the same maximum distance
                from every start, True to use each start's value as its maximum
            chunk_size : number of starts computed at once, by default as
                many as fit in 256 MiB

        Returns:
            Series of distances with a source / target MultiIndex of node ids,
            each start included at distance 0
        """
        # raise before computing if a start is not in the graph
        self.to_internal(starts.index.to_numpy())

        if not (isinstance(limit, bool) and limit):
            return self._base_isochrones(
                starts, self._limit(limit), per_start=False, chunk_size=chunk_size
            )

        # limit=True: group starts with similar maximum distances, so that
        # dijkstra stops early for the starts with a small maximum
        bins = pd.cut(starts, min(25, len(starts)))
        results = [
            self._base_isochrones(
                group, group.max(), per_start=True, chunk_size=chunk_size
            )
            for _, group in starts.groupby(bins, observed=True, sort=False)
        ]
        return pd.concat(results)
