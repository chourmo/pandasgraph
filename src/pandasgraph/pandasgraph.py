import numpy as np
import pandas as pd
import scipy.sparse as ss
import scipy.sparse.csgraph as sc

from pandasgraph.utils import csr_to_source_target, missing_values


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
    forward: pd.Series | None = None,
    backward: pd.Series | None = None,
    weights: pd.Series | None = None,
    reverse_weights: pd.Series | None = None,
    mask: None | pd.Series = None,
) -> "PandasGraph":

    return PandasGraph(
        _optional_column(df, source, mask),
        _optional_column(df, target, mask),
        _optional_column(df, forward, mask),
        _optional_column(df, backward, mask),
        _optional_column(df, weights, mask),
        _optional_column(df, reverse_weights, mask),
    )


class PandasGraph:
    """A scipy class from a pandas dataframe

    Attributes :
        G : scipy graph
        nodes : pd.Series of nodes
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
        """Create a PandasGraph instance, all parameters Series must have the same length
        Arguments :
            - sources : pd.Series of integers, as node id values
            - targets : pd.Series of integers, as node id values
            - forward, backward : Optional Series of boolean values to indicate if the arc is forward or backward, if either is None, the graph is undirected
            - weights : Optional Series of numerical values for forward arcs, if None, the graph is unweighted and every arc costs 1
            - reverse_weights : Optional Series of numerical values for backward arcs, if None, backward arcs cost their weights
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

        self._external_map = self._external_map(_s, _t)
        self._internal_map = self._internal_map(self._external_map)

        rows = self.to_internal(_s)
        cols = self.to_internal(_t)
        data = _w.to_numpy(dtype=np.float64)

        s = max(rows.max(), cols.max()) + 1
        self.G = ss.csr_array((data, (rows, cols)), shape=(s, s))

    def _expand_bidi(
        self, sources, targets, forward, backward, reverse_weights, weights
    ):
        """Expand to bidirectional series, return sources, targets and optionaly weights. pd.Series as input and output"""

        if not self.directed:
            return sources, targets, weights

        _source = self._expand(sources, targets, forward, backward)
        _target = self._expand(targets, sources, forward, backward)

        if weights is None:
            return _source, _target, weights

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
            - dummy Series mapping dummy nodes values as index to original source values. None if no duplicates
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
    def _external_map(source: pd.Series, target: pd.Series) -> np.ndarray:
        """Return a numpy array mapping from external node ids to internal ids"""
        _nodes = pd.concat([source, target], axis=0, ignore_index=True)
        _nodes = _nodes.drop_duplicates(ignore_index=True)
        return _nodes.to_numpy()

    @staticmethod
    def _internal_map(external_map):
        """Return internal mapping cache : array of internal_ids ordered by external ids, missing value are -1"""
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
        """Convert internal indices to external node ids, keeping guard value unchanged."""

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

    def _node_series(
        self,
        values,
        indices=None,
        fill_value=None,
        unique_indices=False,
    ):
        """Return a Series with nodes as index and values, if fill_value is not None, add missing nodes"""
        if fill_value is None and indices is None:
            df = pd.Series(data=values, index=self._external_map)
        elif fill_value is None:
            df = pd.Series(data=values, index=self.to_external(indices))
        else:
            missing = missing_values(
                indices,
                0,
                len(self._external_map),
                assume_unique=unique_indices,
            )
            _idx = np.concatenate([indices, missing])

            if fill_value == 0:
                _vals = np.concatenate([values, np.zeros(len(missing))])
            else:
                _vals = np.concatenate([values, np.repeat(fill_value, len(missing))])
            df = pd.Series(data=_vals, index=self.to_external(_idx))

        # drop multinodes
        if not self.multigraph:
            return df

        return df.loc[df.index < self._multinodes.index.min()]

    # -------------------------------------------------------------------------------------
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
        """Return a pd.DataFrame of source/target directed pairs, different from input dataframe if directed or multigraph"""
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
        """return a tuple of in and out degrees of graph, None if graph is not directed"""
        inn, out = self._csr_degrees()
        return self._node_series(inn), self._node_series(out)

    def _in_degree(
        self, target: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        if target is None:
            inn, _ = self._csr_degrees()
            return np.arange(len(inn)), inn
        return np.unique(target, return_counts=True, sorted=False)

    def in_degree(self) -> pd.Series:
        """return the in degree of graph for all nodes, None if graph is not directed"""
        inn, _ = self._csr_degrees()
        return self._node_series(inn)

    def _out_degree(
        self, source: np.ndarray | None = None
    ) -> tuple[np.ndarray, np.ndarray]:
        if source is None:
            _, out = self._csr_degrees()
            return np.arange(len(out)), out
        return np.unique(source, return_counts=True, sorted=False)

    def out_degree(self) -> pd.Series:
        """return the degree on target for all nodes, None if graph is not directed"""
        _, out = self._csr_degrees()
        return self._node_series(out)

    def deadends(self):
        """Return array of deadend nodes :
        - if non directed, degree = 1
        - else: total degree (in + out) equals 1 (pure source or pure sink)"""

        if not self.directed:
            deg = self.degree()
            return deg.loc[deg == 1].index.values

        in_deg, out_deg = self.in_out_degree()
        total = in_deg + out_deg
        return total.loc[total == 1].index.values

    # -------------------------------------------------------------------------------------
    # Algorithms
    # Connected components

    def components(self) -> pd.DataFrame:
        """Return connected components ids mapped to nodes"""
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

    # -------------------------------------------------------------------------------------
    # Compact
    # Merge non branching segments

    def compact(self):
        """Return ids of non-branching arcs and merge order"""
        if self.directed:
            return self._compact_directed()
        else:
            raise NotImplementedError()

    def _compact_directed(self):
        # find non branching arcs : out_degree of target is 1 or 2 (possibly)
        _, out_deg = self._csr_degrees()
        _, targets = csr_to_source_target(self.G)
        return targets[out_deg[targets] < 3]

    # -------------------------------------------------------------------------------------
    # Dijkstra

    def _st_from_pairs(self, pairs: pd.DataFrame):
        """Map pairs to inner values

        Returns a tuple of:
            a numpy array of inner values
            a numpy array of target values
            a MultiIndex of source / targets padded to square source and targets
            a boolean mask of padded rows

        """
        grped = pairs.reset_index().groupby("source", sort=False)["target"]
        source_size = grped.size().to_numpy()
        max_cols = int(source_size.max())
        n_sources = len(grped)

        keys = np.fromiter(grped.indices.keys(), dtype=np.int64, count=n_sources)
        source = self.to_internal(keys)

        # create a mask of rows to keep before padding
        tiled = np.tile(np.arange(max_cols), (n_sources, 1))
        mask = (tiled < source_size.reshape((-1, 1))).flatten()

        # Preallocate padded array filled with source key (self-loop → distance 0 → filtered out)
        arr = np.repeat(keys[:, np.newaxis], max_cols, axis=1)
        flat_targets = np.concatenate([g.to_numpy() for _, g in grped])
        rows = np.repeat(np.arange(n_sources), source_size)
        cols = np.concatenate([np.arange(s) for s in source_size])
        arr[rows, cols] = flat_targets

        idx = pd.MultiIndex.from_arrays(
            [np.repeat(keys, max_cols), arr.flatten()],
            names=pairs.index.names,
        )
        return source, self.to_internal(arr), idx, mask

    @staticmethod
    def _distances(targets: np.ndarray, dist: np.ndarray) -> pd.Series:
        """Create distances Series"""
        return pd.Series(np.take_along_axis(dist, targets, axis=1).flatten())

    def _paths(self, targets: np.ndarray, predecessors: np.ndarray) -> pd.Series:
        """Create Paths from source (as index) to path, last point being destination, source/target as index"""

        # res is a list of one dimensional arrays, one for each source/target pair
        res = [targets.flatten().reshape(-1, 1)]
        pairs = targets.copy()

        while True:
            # Protect against -9999 sentinel (scipy "no predecessor") before indexing
            mask = pairs == -9999
            safe_pairs = np.where(mask, 0, pairs)
            pairs = np.take_along_axis(predecessors, safe_pairs, axis=1)
            pairs = np.where(mask, -9999, pairs)
            if np.all(pairs == -9999):
                break
            res.append(pairs.flatten().reshape(-1, 1))

        # group results and reverse order
        res = np.flip(np.concatenate(res, axis=1), axis=1)

        # map to external node values
        res = self.to_external(res, guard=-9999)

        results = pd.Series(list(res[...]))

        # remove out of bound nodes

        if self.multigraph:
            min_id = self._multinodes.index.min()
            return results.apply(lambda x: x[(x != -9999) & (x < min_id)])
        else:
            return results.apply(lambda x: x[x != -9999])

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
        bins = pd.cut(pairs.groupby("source", sort=False).max(), 25)
        res["_bin"] = bins.reindex(index=res.index, level=0)
        return res

    def _base_shortest_paths(
        self,
        pairs: pd.Series,
        limit: float = np.inf,
        per_pair: bool = False,
    ) -> pd.DataFrame:
        # convert start and targets to inner nodes indices
        source, target, index, mask = self._st_from_pairs(pairs)

        # no limit is np.inf
        _dist, _path = sc.dijkstra(
            self.G,
            directed=self.directed,
            indices=source,
            limit=limit,
            return_predecessors=True,
        )

        dist_df = self._distances(target, _dist)
        path_df = self._paths(target, _path)
        df = pd.DataFrame({"distance": dist_df, "path": path_df})

        # mask drops the padding rows: a distance of 0 is a valid result
        df = df.set_index(index)
        df = df.loc[(mask) & (df.distance != np.inf)]

        df = pd.merge(
            df,
            pairs.to_frame("base_distance"),
            left_index=True,
            right_index=True,
            how="left",
        )

        return self._filter_limit(df, limit, per_pair)

    def shortest_paths(
        self,
        pairs: pd.Series,
        limit: bool | float = False,
    ) -> pd.DataFrame:
        """Return a DataFrame of distances and paths between pairs of start and end nodes

        Arguments:
            pairs : Series with MultiIndex sources and target node pairs, value is a distance
            limit : False for no limit, a number for the same maximum distance
                for every pair, True to use each pair's value as its maximum

        Returns:
            DataFrame with same index, with columns distance, path as an array
            of nodes and base_distance as the pair's value. Pairs without a
            path, or further apart than their limit, are dropped"""

        if not (isinstance(limit, bool) and limit):
            return self._base_shortest_paths(pairs, self._limit(limit))

        res = self._limit_bins(pairs)
        results = [
            self._base_shortest_paths(
                group["_values"], limit=name.right, per_pair=True
            )
            for name, group in res.groupby("_bin", sort=False)
        ]
        return pd.concat(results)

    def _base_shortest_distances(
        self,
        pairs: pd.Series,
        limit: float = np.inf,
        per_pair: bool = False,
    ) -> pd.DataFrame:

        # convert start and targets to inner nodes indices
        source, target, index, mask = self._st_from_pairs(pairs)

        _dist = sc.dijkstra(
            self.G,
            directed=self.directed,
            indices=source,
            limit=limit,
            return_predecessors=False,
        )

        dist_df = self._distances(target, _dist)
        df = pd.Series(dist_df).to_frame("distance")
        df.index = index
        df = df.loc[mask]
        df = pd.merge(
            df,
            pairs.to_frame("base_distance"),
            left_index=True,
            right_index=True,
            how="left",
        )

        return self._filter_limit(df, limit, per_pair)

    def shortest_distances(
        self,
        pairs: pd.Series,
        limit: bool | float = False,
    ) -> pd.DataFrame:
        """Return a DataFrame of distances between pairs of start and end nodes

        Arguments:
            pairs : Series with MultiIndex sources and target node pairs, value is a distance
            limit : False for no limit, a number for the same maximum distance
                for every pair, True to use each pair's value as its maximum

        Returns:
            DataFrame with same index, with columns distance and base_distance
            as the pair's value. Without limit, pairs without a path have an
            inf distance; with a limit, pairs further apart are dropped"""

        if not (isinstance(limit, bool) and limit):
            return self._base_shortest_distances(pairs, self._limit(limit))

        res = self._limit_bins(pairs)
        results = [
            self._base_shortest_distances(
                group["_values"], limit=name.right, per_pair=True
            )
            for name, group in res.groupby("_bin", sort=False)
        ]
        return pd.concat(results)

    def _base_isochrones(
        self, starts: pd.Series, limit: float, per_start: bool
    ) -> pd.Series:
        """Distances from starts to the nodes reached within limit.

        If per_start, each start's value is also its own maximum distance.
        """
        start_ids = starts.index.to_numpy()
        internal = self.to_internal(start_ids)

        _dist = sc.dijkstra(
            self.G,
            directed=self.directed,
            indices=internal,
            limit=limit,
            return_predecessors=False,
        )
        _dist = np.atleast_2d(_dist)
        if per_start:
            _dist[_dist > starts.to_numpy().reshape(-1, 1)] = np.inf

        rows, cols = np.nonzero(np.isfinite(_dist))
        targets = self.to_external(cols)
        df = pd.Series(
            _dist[rows, cols],
            index=pd.MultiIndex.from_arrays(
                [start_ids[rows], targets], names=["source", "target"]
            ),
        )

        # drop multigraph dummy nodes
        if self.multigraph:
            df = df.loc[targets < self._multinodes.index.min()]
        return df

    def isochrones(self, starts: pd.Series, limit: bool | float = False) -> pd.Series:
        """Distances from start nodes to every node they reach.

        Arguments:
            starts : Series with start node ids as index, values are maximum distances
            limit : False for no limit, a number for the same maximum distance
                from every start, True to use each start's value as its maximum

        Returns:
            Series of distances with a source / target MultiIndex of node ids,
            each start included at distance 0
        """
        # raise before computing if a start is not in the graph
        self.to_internal(starts.index.to_numpy())

        if not (isinstance(limit, bool) and limit):
            return self._base_isochrones(
                starts, self._limit(limit), per_start=False
            )

        # limit=True: group starts with similar maximum distances, so that
        # dijkstra stops early for the starts with a small maximum
        bins = pd.cut(starts, min(25, len(starts)))
        results = [
            self._base_isochrones(group, group.max(), per_start=True)
            for _, group in starts.groupby(bins, observed=True, sort=False)
        ]
        return pd.concat(results)
