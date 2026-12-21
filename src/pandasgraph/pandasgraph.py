from functools import cached_property

import numpy as np
import pandas as pd
import pyarrow as pa
import scipy.sparse as ss
import scipy.sparse.csgraph as sc

from pandasgraph.aggregate import aggregate as _aggregate
from pandasgraph.nearest import reach_k as _reach_k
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
            - sources : pd.Series of node ids: integers of any size and
              sign, text..., without missing values
            - targets : pd.Series of node ids
            - forward, backward : Optional Series of booleans, true if the arc
              can be travelled from source to target, and from target to
              source; missing values are False. Give both for a directed
              graph, or neither for an undirected one
            - weights : Optional Series of numbers, cost of forward arcs. If
              None, the graph is unweighted and every arc costs 1
            - reverse_weights : Optional Series of numbers, cost of backward
              arcs. If None, backward arcs cost their weights

        Series are matched by index labels: the other Series must have the
        index of sources, in any order. Arrays are matched by position.

        Weights of the arcs that can be travelled must be finite and
        non-negative: a NaN, an inf or a negative weight raises a ValueError.
        """

        if not isinstance(sources, pd.Series):
            sources = pd.Series(self._column("sources", sources, len(sources)))
        index = sources.index
        targets = self._aligned("targets", targets, index)
        forward = self._aligned("forward", forward, index)
        backward = self._aligned("backward", backward, index)
        weights = self._aligned("weights", weights, index)
        reverse_weights = self._aligned("reverse_weights", reverse_weights, index)

        if reverse_weights is not None and weights is None:
            raise ValueError("reverse_weights needs weights")
        if (forward is None) != (backward is None):
            raise ValueError(
                "Give both forward and backward for a directed graph, or neither"
            )
        self._check_ids("sources", sources)
        self._check_ids("targets", targets)
        forward = self._directions("forward", forward)
        backward = self._directions("backward", backward)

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
        if len(_s) == 0:
            raise ValueError("A graph needs at least one arc that can be travelled")

        # only the weights of the arcs kept: a one-way edge may have no
        # reverse weight
        data = _w.to_numpy(dtype=np.float64, na_value=np.nan)
        if not np.isfinite(data).all():
            raise ValueError("Weights must be finite numbers, without NaN or inf")
        # Dijkstra needs non-negative weights: a negative weight gives wrong
        # costs, and a negative two-way edge makes scipy loop forever
        if (data < 0).any():
            raise ValueError("Weights must be non-negative")

        # node ids numbered from 0, in order of first appearance
        m = len(_s)
        codes, uniques = pd.factorize(pd.concat([_s, _t], ignore_index=True))
        n = len(uniques)

        # parallel arcs go through dummy nodes, numbered after the real ones
        rows, cols, data, dummy_sources = self._expand_multi(
            codes[:m], codes[m:], data, n
        )
        self.multigraph = dummy_sources is not None
        self._dummy_sources = dummy_sources

        # internal index -> node id, and node id -> internal index
        self._external_map = uniques.to_numpy()
        self._internal_map = self._make_internal_map(self._external_map)

        size = n if dummy_sources is None else n + len(dummy_sources)
        self.G = ss.csr_array((data, (rows, cols)), shape=(size, size))

    @staticmethod
    def _column(name: str, values, length: int) -> np.ndarray:
        """values as a 1D array of length"""
        arr = np.asarray(values)
        if arr.ndim != 1:
            raise ValueError(f"{name} must be one-dimensional")
        if len(arr) != length:
            raise ValueError(f"Sources and {name} must have same length")
        return arr

    @classmethod
    def _aligned(cls, name: str, values, index: pd.Index) -> pd.Series | None:
        """values as a Series with index: a Series is matched by labels, in
        any order, an array by position"""
        if values is None:
            return None
        if not isinstance(values, pd.Series):
            return pd.Series(cls._column(name, values, len(index)), index=index)
        if len(values) != len(index):
            raise ValueError(f"Sources and {name} must have same length")
        if values.index.equals(index):
            return values
        if (
            index.is_unique
            and values.index.is_unique
            and values.index.isin(index).all()
        ):
            return values.reindex(index)
        raise ValueError(
            f"{name} must have the index of sources, in any order, or be an array"
        )

    @staticmethod
    def _directions(name: str, values: pd.Series | None) -> pd.Series | None:
        """Booleans of forward or backward, missing values being False:
        integers would be read as index labels by .loc"""
        if values is None:
            return None
        boolean = pd.api.types.is_bool_dtype(values.dtype) or (
            values.dtype == object
            and pd.api.types.infer_dtype(values, skipna=True) in ("boolean", "empty")
        )
        if not (boolean or pd.api.types.is_numeric_dtype(values.dtype)):
            raise ValueError(f"{name} must be booleans, not {values.dtype}")
        return values.fillna(False).astype(bool)

    @staticmethod
    def _check_ids(name: str, ids: pd.Series) -> None:
        """Node ids may be any values, but not missing ones"""
        if ids.isna().any():
            raise ValueError(f"Node ids must not be missing, {name} has NA")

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
    def _expand_multi(
        rows: np.ndarray, cols: np.ndarray, data: np.ndarray, n: int
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray | None]:
        """Arcs of a graph without parallel arcs: each arc of a duplicated
        (source, target) pair goes through its own dummy node,
        source -(0)-> dummy -(weight)-> target. Dummies are numbered from n.

        Returns rows, cols and data: arcs without duplicates, arcs to the
        dummies, then arcs from the dummies; and the source of each dummy,
        None if there are no duplicates."""
        dup = pd.DataFrame({"s": rows, "t": cols}).duplicated(keep=False).to_numpy()
        if not dup.any():
            return rows, cols, data, None

        single = ~dup
        dummies = np.arange(n, n + dup.sum())
        return (
            np.r_[rows[single], rows[dup], dummies],
            np.r_[cols[single], dummies, cols[dup]],
            np.r_[data[single], np.zeros(len(dummies)), data[dup]],
            rows[dup],
        )

    # dense lookup of non-negative integer ids, used up to this many entries
    # per node (8 bytes each); a hash lookup otherwise
    _DENSE_IDS = 4

    @classmethod
    def _make_internal_map(cls, external_map: np.ndarray) -> np.ndarray | None:
        """Array of internal indices indexed by node ids, -1 for ids that are
        not nodes: for non-negative integer ids up to _DENSE_IDS times the
        number of nodes, None otherwise"""
        if external_map.dtype.kind not in "iu":
            return None
        low, high = external_map.min(), external_map.max()
        if low < 0 or high >= cls._DENSE_IDS * len(external_map) + 1024:
            return None
        arr = np.full(int(high) + 1, -1, dtype=np.int64)
        arr[external_map] = np.arange(len(external_map))
        return arr

    @cached_property
    def _node_index(self) -> pd.Index:
        """Node ids by internal index, for hash lookups"""
        return pd.Index(self._external_map)

    @property
    def _n_real(self) -> int:
        """Number of nodes, without multigraph dummy nodes"""
        return len(self._external_map)

    @staticmethod
    def _as_array(ids) -> np.ndarray:
        """ids as a 1D array: a list, tuple, Series, Index or array"""
        if isinstance(ids, (pd.Series, pd.Index)):
            arr = ids.to_numpy()
        elif isinstance(ids, (np.ndarray, list, tuple)):
            arr = np.asarray(ids)
        else:
            raise ValueError(
                "ids must be a list, a tuple, a Series, an Index or an array"
            )
        if arr.ndim != 1:
            raise ValueError("ids must be one-dimensional")
        return arr

    @classmethod
    def _map_ids(cls, ids, mapper):
        if ids is None:
            return ids
        return np.take(mapper, cls._as_array(ids))

    def to_internal(self, ids: pd.Series | np.ndarray | list | None) -> np.ndarray:
        """Convert node ids to np.array of internal indices: a dense table
        for small non-negative integer ids, a hash lookup otherwise.

        Raise a ValueError if an id is not a node of the graph."""
        if ids is None:
            return ids

        arr = self._as_array(ids)
        if len(arr) == 0:
            return np.zeros(0, dtype=np.int64)

        dense = self._internal_map
        if dense is not None and arr.dtype.kind in "iu":
            # ids out of the dense map, or mapped to -1, are not in the graph
            inside = (arr >= 0) & (arr < len(dense))
            internal = np.full(len(arr), -1, dtype=np.int64)
            internal[inside] = dense[arr[inside]]
        else:
            internal = self._node_index.get_indexer(arr)
        unknown = internal < 0
        if unknown.any():
            ids = pd.unique(arr[unknown])[:5]
            raise ValueError(f"Nodes not in graph: {ids.tolist()}")
        return internal.astype(np.int64, copy=False)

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
        # multigraph dummy nodes come after the real ones
        return pd.Series(data=values[: self._n_real], index=self._external_map)

    # ----------------------------------------------------------------------------------
    # Graph properties

    @property
    def nodes(self):
        """Return a Series of node ids, indexed by internal index, in order of
        first appearance in the edges"""
        return pd.Series(self._external_map)

    def edges(self, source_name="source", target_name="target"):
        """Return a DataFrame of source / target pairs, one per arc: both
        directions of a two-way edge in a directed graph"""
        _source, _target = csr_to_source_target(self.G)

        if self.multigraph:
            # an arc source -> dummy -> target is given once, from the dummy
            n = self._n_real
            keep = _target < n
            _source, _target = _source[keep], _target[keep]
            dummy = _source >= n
            _source[dummy] = self._dummy_sources[_source[dummy] - n]

        return pd.DataFrame(
            {
                source_name: self.to_external(_source),
                target_name: self.to_external(_target),
            }
        )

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

    @cached_property
    def _id_type(self) -> pa.DataType:
        """pyarrow type of the node ids: int64 for integers, inferred
        otherwise (strings...)"""
        if self._external_map.dtype.kind in "iu":
            return pa.int64()
        return pa.array(self._external_map[:1]).type

    def _list_array(self, values: np.ndarray, counts: np.ndarray) -> pa.Array:
        """A pyarrow list array of node ids, split in lists of counts items"""
        offsets = np.zeros(len(counts) + 1, dtype=np.int64)
        np.cumsum(counts, out=offsets[1:])
        values = pa.array(values, type=self._id_type)
        if offsets[-1] < 2**31:
            return pa.ListArray.from_arrays(offsets.astype(np.int32), values)
        return pa.LargeListArray.from_arrays(offsets, values)

    @staticmethod
    def _limit(limit: bool | float, per_value: bool = False) -> float:
        """Maximum distance of a limit that is False (no limit) or a number.

        per_value: the method also takes True, handled before"""
        if limit is False:
            return np.inf
        if isinstance(limit, (int, float, np.integer, np.floating)) and not isinstance(
            limit, bool
        ):
            if not limit >= 0:
                raise ValueError(f"limit must be non-negative, not {limit}")
            return float(limit)
        choices = "False, True" if per_value else "False"
        raise ValueError(
            f"limit must be {choices} or a non-negative number, not {limit!r}"
        )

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
            if self.multigraph:
                # drop the dummy nodes of parallel edges
                pair_id = np.repeat(np.arange(len(count)), count)
                real = path < self._n_real
                path = path[real]
                count = np.bincount(pair_id[real], minlength=len(count))
            path = self.to_external(path)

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
                pairs, self._limit(limit, per_value=True), chunk_size=chunk_size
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
                pairs, self._limit(limit, per_value=True), chunk_size=chunk_size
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
        distances = np.concatenate(distances) if distances else np.zeros(0)

        # drop multigraph dummy nodes
        if self.multigraph:
            real = cols < self._n_real
            rows, cols, distances = rows[real], cols[real], distances[real]
        return pd.Series(
            distances,
            index=pd.MultiIndex.from_arrays(
                [start_ids[rows], self.to_external(cols)], names=["source", "target"]
            ),
        )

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
                starts,
                self._limit(limit, per_value=True),
                per_start=False,
                chunk_size=chunk_size,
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

    # ----------------------------------------------------------------------------------
    # Reach: best cost of every node from several starts

    @cached_property
    def _reach_graph(self) -> ss.csr_array:
        """The graph as a directed matrix: both arcs of an undirected edge, and
        the cheapest of parallel arcs"""
        if self.directed:
            return self.G

        coo = self.G.tocoo()
        rows = np.r_[coo.row, coo.col]
        cols = np.r_[coo.col, coo.row]
        data = np.r_[coo.data, coo.data]
        # cheapest first, then keep the first arc of each (row, col)
        order = np.lexsort((data, cols, rows))
        rows, cols, data = rows[order], cols[order], data[order]
        first = np.r_[True, (rows[1:] != rows[:-1]) | (cols[1:] != cols[:-1])]
        n = self.G.shape[0]
        return ss.csr_array((data[first], (rows[first], cols[first])), shape=(n, n))

    @cached_property
    def _reach_graph_reversed(self) -> ss.csr_array:
        """_reach_graph with every arc reversed: a search on it gives the costs
        from each node to its sources. The same matrix if undirected"""
        if not self.directed:
            return self._reach_graph
        return self._reach_graph.T.tocsr()

    @staticmethod
    def _start_costs(starts: pd.Series):
        """Groups, node ids and costs of starts, indexed by node ids or by
        (group, node) ids.

        Returns group codes, group labels (None without groups), node ids,
        costs, and the names of the result index"""
        if not isinstance(starts, pd.Series):
            raise ValueError("starts must be a Series")

        costs = starts.to_numpy(dtype=np.float64, na_value=np.nan)
        # NaN fails both tests
        if not (np.isfinite(costs) & (costs >= 0)).all():
            raise ValueError("Start costs must be finite and non-negative")

        index = starts.index
        if not isinstance(index, pd.MultiIndex):
            name = "node" if index.name is None else index.name
            codes = np.zeros(len(index), dtype=np.int64)
            return codes, None, index.to_numpy(), costs, [name]

        if index.nlevels != 2:
            raise ValueError("starts index must be node ids, or (group, node) ids")
        codes, labels = pd.factorize(index.get_level_values(0), use_na_sentinel=False)
        names = [
            default if name is None else name
            for name, default in zip(index.names, ("group", "node"), strict=True)
        ]
        return codes, labels, index.get_level_values(1).to_numpy(), costs, names

    def _lowest_per_node(
        self, codes: np.ndarray, nodes: np.ndarray, costs: np.ndarray
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """The lowest cost of each (code, internal node), ordered by code then
        node"""
        # one integer key per (code, node): a hash groupby is much faster
        # than sorting on three keys
        n = self.G.shape[0]
        key = codes.astype(np.int64) * n + nodes
        lowest = pd.Series(costs).groupby(key, sort=True).min()
        key = lowest.index.to_numpy(dtype=np.int64)
        return key // n, key % n, lowest.to_numpy()

    @cached_property
    def _id_rank(self) -> np.ndarray:
        """Rank of the id of each real node among the sorted ids, by internal
        index: sorting by rank is sorting by id, without comparing ids"""
        order = np.argsort(self._external_map, kind="stable")
        rank = np.empty(len(order), dtype=np.int64)
        rank[order] = np.arange(len(order))
        return rank

    def _reach_series(self, codes, labels, internal, costs, names) -> pd.Series:
        """Series of costs indexed by node ids, or (group, node) ids if labels
        are given, ordered by group then node id; nodes given by internal
        index"""
        order = np.lexsort((self._id_rank[internal], codes))
        codes, costs = codes[order], costs[order]
        nodes = self.to_external(internal[order])
        if labels is None:
            index = pd.Index(nodes, name=names[0])
        else:
            index = pd.MultiIndex.from_arrays([labels.take(codes), nodes], names=names)
        return pd.Series(costs, index=index, name="cost")

    def _real_nodes(self) -> np.ndarray | None:
        """Boolean mask of the internal nodes that are not multigraph dummies,
        None if there are no dummies"""
        if not self.multigraph:
            return None
        return np.arange(self.G.shape[0]) < self._n_real

    def reach(
        self,
        starts: pd.Series,
        limit: bool | float = False,
        chunk_size: int | None = None,
        reverse: bool = False,
    ) -> pd.Series:
        """Lowest cost of every node reached from several starts.

        A node's cost is the lowest, over the starts, of the start's cost plus
        the distance from the start to the node: each search starts from all
        its starts at once.

        Arguments:
            starts : Series of start costs (finite, >= 0), indexed by node
                ids for one search, or by (group, node) ids for one search
                per group. A start repeated in a search keeps its lowest cost
            limit : False for no limit, or the maximum cost of a node, start
                cost included
            chunk_size : number of groups computed at once, by default as
                many as fit in 256 MiB
            reverse : if True, the cost of a node is from the node to the
                starts, such as the time to the nearest equipment on a
                directed graph. The same as False on an undirected graph

        Returns:
            Series "cost" indexed by node ids, or by (group, node) ids, ordered
            by group, in order of first appearance, then by node id. Starts
            are included at their cost if it is within limit.
        """
        limit = self._limit(limit)
        codes, labels, nodes, costs, names = self._start_costs(starts)
        internal = self.to_internal(nodes)
        empty = np.zeros(0, dtype=np.int64)
        if len(internal) == 0:
            return self._reach_series(empty, labels, empty, np.zeros(0), names)

        # one virtual source per group, with an arc to each of its starts
        codes, internal, costs = self._lowest_per_node(codes, internal, costs)
        graph = self._reach_graph_reversed if reverse else self._reach_graph
        n = graph.shape[0]
        n_groups = int(codes[-1]) + 1
        size = self._chunk_size(chunk_size, 8)
        chunk_starts = np.arange(0, n_groups, size)
        bounds = np.searchsorted(codes, np.r_[chunk_starts, n_groups])
        real = self._real_nodes()

        res_codes, res_nodes, res_costs = [], [], []
        for k, first in enumerate(chunk_starts):
            k_groups = min(size, n_groups - first)
            rows = slice(bounds[k], bounds[k + 1])
            counts = np.bincount(codes[rows] - first, minlength=k_groups)
            augmented = ss.csr_array(
                (
                    np.r_[graph.data, costs[rows]],
                    np.r_[graph.indices, internal[rows]],
                    np.r_[graph.indptr, graph.indptr[-1] + np.cumsum(counts)],
                ),
                shape=(n + k_groups, n + k_groups),
            )
            dist = sc.dijkstra(
                augmented,
                directed=True,
                indices=np.arange(n, n + k_groups),
                limit=limit,
            )
            dist = np.atleast_2d(dist)[:, :n]
            reached = np.isfinite(dist)
            if real is not None:
                reached &= real
            r, c = np.nonzero(reached)
            res_codes.append(r + first)
            res_nodes.append(c)
            res_costs.append(dist[r, c])
            # free the chunk's matrix before computing the next one
            del dist, reached, augmented

        return self._reach_series(
            np.concatenate(res_codes),
            labels,
            np.concatenate(res_nodes),
            np.concatenate(res_costs),
            names,
        )

    def reach_table(
        self,
        starts: pd.Index | np.ndarray | list,
        limit: bool | float,
        chunk_size: int | None = None,
        reverse: bool = False,
    ) -> "ReachTable":
        """Costs from each start to the nodes it reaches within limit, to be
        combined many times with start costs by ReachTable.combine.

        Arguments:
            starts : node ids, duplicates are computed once
            limit : maximum cost stored, False for no limit
            chunk_size : number of starts computed at once, by default as
                many as fit in 256 MiB
            reverse : if True, costs from each node to the starts, as in reach
        """
        return ReachTable(self, starts, limit, chunk_size, reverse)

    def reach_k(
        self,
        starts: pd.Series,
        k: int = 1,
        limit: bool | float = False,
        reverse: bool = False,
        engine: str = "scipy",
        precompute: bool | float | None = None,
        memory: float | int = 0.1,
        chunk_size: int | None = None,
    ) -> pd.DataFrame:
        """The k nearest starts of every node, and their costs, as pandana
        nearest_pois: the 3 nearest pharmacies, the nearest school of each type...

        A node's cost to a start is the start's cost plus the distance from
        the start to the node, or from the node to the start if reverse.

        Arguments:
            starts : Series of start costs (finite, >= 0), indexed by node
                ids, or by (group, node) ids for the nearest starts of each
                group. A start repeated in a group keeps its lowest cost
            k : number of nearest starts of each node
            limit : False for no limit, or the maximum cost, start cost
                included
            reverse : if True, costs from each node to the starts, such as
                the time to the nearest equipments on a directed graph
            engine : "scipy" (one Dijkstra per group for k = 1, per start
                for k > 1) or "pandana" (optional dependency, AGPL-3.0: needs
                a finite limit and start costs of 0, truncates each arc
                weight to 0.001)
            precompute, memory : pandana only, as in aggregate
            chunk_size : scipy with k > 1 only, number of starts computed at
                once, by default as many as fit in 256 MiB

        Returns:
            DataFrame indexed by [group,] node and rank (1 for the nearest),
            with columns start (node id of the start) and cost, ordered by
            group, in order of first appearance, node id and rank. Ties are
            ranked by start id. A node with fewer than k starts within limit
            has fewer rows, a node without any has none.
        """
        return _reach_k(
            self,
            starts,
            k=k,
            limit=limit,
            reverse=reverse,
            engine=engine,
            precompute=precompute,
            memory=memory,
            chunk_size=chunk_size,
        )

    # ----------------------------------------------------------------------------------
    # Aggregate: values within a distance of every node

    def aggregate(
        self,
        values: pd.Series | pd.DataFrame,
        distance: float | list[float],
        agg: str = "sum",
        decay: str = "flat",
        direction: str = "from",
        engine: str = "scipy",
        precompute: bool | float | None = None,
        memory: float | int = 0.1,
        chunk_size: int | None = None,
    ) -> pd.Series | pd.DataFrame:
        """Aggregate, for every node, the values of the nodes within distance:
        jobs reachable in 30 minutes, shops within 500 m...

        Arguments:
            values : Series or DataFrame of numbers indexed by node ids, several
                rows may have the same node. NaN are ignored
            distance : maximum distance, included, or a list of distances
                computed at once
            agg : "sum", "count", "mean", "min" or "max"
            decay : weight of a value at distance d within radius D, for sum
                and mean only: "flat" (1), "linear" (1 - d / D) or "exp"
                ("exponential", exp(-d / D)). mean is the mean of the weighted
                values, as in pandana, not a weighted mean
            direction : "from" for the values reached from each node, "to" for
                the values that reach each node. Same results if undirected
            engine : "scipy" (exact, one Dijkstra per node with values) or
                "pandana" (optional dependency, AGPL-3.0, multithreaded). pandana
                truncates each arc weight to 0.001 and stores values as
                float32: use units such as seconds or meters. Arcs of weight 0
                count 0.001
            precompute : pandana only, distance of the ranges cached for every
                node, which speeds up aggregations up to that distance. None
                estimates the largest one, at most distance, that fits in
                memory; False does not precompute
            memory : pandana only, budget of the precompute estimate: a float
                in (0, 1] is a fraction of the total memory (of the machine,
                not of a container), an int a number of bytes
            chunk_size : scipy only, number of nodes with values computed at
                once, by default as many as fit in 256 MiB

        Returns:
            For every node, indexed by node id: a Series for a Series of values
            and one distance, otherwise a DataFrame with one column per value
            column, per distance, or per (column, distance). Nodes without any
            value get 0 for sum and count, NaN for mean, min and max.
        """
        return _aggregate(
            self,
            values,
            distance,
            agg=agg,
            decay=decay,
            direction=direction,
            engine=engine,
            precompute=precompute,
            memory=memory,
            chunk_size=chunk_size,
        )


class ReachTable:
    """Costs from start nodes to the nodes they reach within a limit.

    Built by PandasGraph.reach_table, the table is computed once: combine then
    gives, for any start costs, the same lowest costs as PandasGraph.reach,
    without a new search. Costs are stored as float32.

    Attributes:
        graph : the PandasGraph
        starts : pd.Index of start node ids
        limit : maximum cost stored, inf without limit
        reverse : if True, costs are from each node to its start
        offsets : int64 array, the nodes reached from starts[i] are
            nodes[offsets[i]:offsets[i + 1]]
        nodes : internal indices of the reached nodes, int32 below 2**31 nodes
        costs : float32 array, cost of each reached node from its start
    """

    def __init__(
        self,
        graph: PandasGraph,
        starts: pd.Index | np.ndarray | list,
        limit: bool | float,
        chunk_size: int | None = None,
        reverse: bool = False,
    ):
        self.graph = graph
        self.limit = graph._limit(limit)
        self.reverse = bool(reverse)
        ids = pd.unique(np.asarray(starts))
        if len(ids) == 0:
            # an empty list gives float ids
            ids = ids.astype(np.int64)
        self.starts = pd.Index(ids, name="start")
        internal = graph.to_internal(ids)

        n = graph.G.shape[0]
        node_type = np.int32 if n < 2**31 else np.int64
        size = graph._chunk_size(chunk_size, 8)
        real = graph._real_nodes()

        search = graph._reach_graph_reversed if reverse else graph._reach_graph
        counts, nodes, costs = [], [], []
        for first in range(0, len(internal), size):
            dist = np.atleast_2d(
                sc.dijkstra(
                    search,
                    directed=True,
                    indices=internal[first : first + size],
                    limit=self.limit,
                )
            )
            reached = np.isfinite(dist)
            if real is not None:
                reached &= real
            r, c = np.nonzero(reached)
            counts.append(np.bincount(r, minlength=dist.shape[0]))
            nodes.append(c.astype(node_type))
            costs.append(dist[r, c].astype(np.float32))
            # free the chunk's matrix before computing the next one
            del dist, reached

        self.offsets = np.zeros(len(ids) + 1, dtype=np.int64)
        if counts:
            np.cumsum(np.concatenate(counts), out=self.offsets[1:])
        self.nodes = np.concatenate(nodes) if nodes else np.zeros(0, node_type)
        self.costs = np.concatenate(costs) if costs else np.zeros(0, np.float32)

    def __len__(self) -> int:
        return len(self.starts)

    def __repr__(self) -> str:
        return (
            f"ReachTable({len(self.starts)} starts, {len(self.nodes)} costs, "
            f"limit={self.limit})"
        )

    @property
    def nbytes(self) -> int:
        """Memory used by the offsets, nodes and costs arrays"""
        return self.offsets.nbytes + self.nodes.nbytes + self.costs.nbytes

    def combine(
        self,
        starts: pd.Series,
        limit: bool | float = False,
        cap: float | None = None,
    ) -> pd.Series:
        """Lowest cost of every node reached from several starts, as
        PandasGraph.reach, from the costs of the table.

        A node's cost is the lowest, over the starts, of the start's cost plus
        the table cost from the start to the node, if the table cost is within
        cap and the total within limit. With limit at most the table limit and
        no cap, the result is the one of reach, up to float32 rounding.

        Arguments:
            starts : Series of start costs (finite, >= 0), indexed by start
                node ids for one search, or by (group, start) ids for one
                search per group. Every start must be in the table
            limit : False for no limit, or the maximum cost of a node, start
                cost included
            cap : maximum table cost from a start, by default the table limit.
                Above the table limit, raise a ValueError

        Returns:
            Series "cost" indexed by node ids, or by (group, node) ids, ordered
            by group, in order of first appearance, then by node id.
        """
        limit = PandasGraph._limit(limit)
        cap = self.limit if cap is None else float(cap)
        if cap > self.limit:
            raise ValueError(f"cap {cap} is above the table limit {self.limit}")

        codes, labels, ids, start_costs, names = PandasGraph._start_costs(starts)
        rows = self.starts.get_indexer(ids)
        if (rows < 0).any():
            unknown = pd.unique(ids[rows < 0])[:5]
            raise ValueError(f"Starts not in table: {unknown.tolist()}")

        codes, nodes, total = self._lowest_costs(
            rows, codes, start_costs, np.full(len(rows), cap), limit
        )
        return self.graph._reach_series(codes, labels, nodes, total, names)

    def _lowest_costs(
        self,
        rows: np.ndarray,
        codes: np.ndarray,
        start_costs: np.ndarray,
        caps: np.ndarray,
        limit: float,
    ) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
        """Lowest start cost plus table cost of every (code, node), for starts
        given by their table row, code, start cost and maximum table cost.

        Returns codes, internal nodes and costs, ordered by code then node."""
        # the table rows of every start, one after the other
        lengths = self.offsets[rows + 1] - self.offsets[rows]
        entry = np.repeat(np.arange(len(rows)), lengths)
        shift = np.cumsum(lengths) - lengths - self.offsets[rows]
        flat = np.arange(lengths.sum()) - np.repeat(shift, lengths)

        cost = self.costs[flat]
        keep = cost <= caps[entry]
        entry, flat = entry[keep], flat[keep]
        total = start_costs[entry] + cost[keep].astype(np.float64)
        keep = total <= limit
        entry, flat, total = entry[keep], flat[keep], total[keep]

        codes, nodes, total = self.graph._lowest_per_node(
            codes[entry], self.nodes[flat], total
        )
        return codes, nodes, total

    def to_series(self) -> pd.Series:
        """Table costs as float64, indexed by (start, node) ids, in table
        order"""
        counts = np.diff(self.offsets)
        index = pd.MultiIndex.from_arrays(
            [self.starts.repeat(counts), self.graph.to_external(self.nodes)],
            names=["start", "node"],
        )
        return pd.Series(self.costs.astype(np.float64), index=index, name="cost")
