import logging
from functools import cached_property

import numpy as np
import pandas as pd
import pyarrow as pa
import scipy.sparse as ss
import scipy.sparse.csgraph as sc

from pandasgraph._typing import ArrayLike
from pandasgraph.aggregate import aggregate as _aggregate
from pandasgraph.nearest import reach_k as _reach_k
from pandasgraph.utils import check_direction, csr_to_source_target

logger = logging.getLogger(__name__)


def _column_values(df: pd.DataFrame, value, name: str):
    """One value per row of df: a column name, a Series with the index of
    df, an array or list of the same length; None stays None"""
    if value is None:
        return None
    if isinstance(value, str):
        if value not in df.columns:
            raise ValueError(f"Column {value} not found for {name}")
        return df[value]
    if isinstance(value, pd.Series):
        if not value.index.equals(df.index):
            raise ValueError(f"{name} must have the index of df")
        return value
    arr = np.asarray(value)
    if arr.ndim != 1 or len(arr) != len(df):
        raise ValueError(f"{name} must have one value per row of df")
    return pd.Series(arr, index=df.index)


class PandasGraph:
    """A scipy sparse graph built from pandas Series of edges, with results
    indexed by node ids.

    All Series must have the same length. Series are matched by index labels:
    the other Series must have the index of `sources`, in any order. Arrays
    are matched by position.

    Parameters
    ----------
    sources : pandas.Series
        Node ids: integers of any size and sign, text..., without missing
        values.
    targets : pandas.Series
        Node ids.
    forward, backward : pandas.Series, optional
        Booleans, true if the arc can be travelled from source to target, and
        from target to source; missing values are False. Give both for a
        directed graph, or neither for an undirected one.
    weights : pandas.Series, optional
        Numbers, cost of forward arcs. If None, the graph is unweighted and
        every arc costs 1.
    reverse_weights : pandas.Series, optional
        Numbers, cost of backward arcs. If None, backward arcs cost their
        weights.
    directed : bool, optional
        None (default) for directed if `forward` and `backward` are given;
        True without `forward` and `backward` for one-way arcs from source to
        target; False for undirected.

    Attributes
    ----------
    matrix : scipy.sparse.csr_array
        The graph, indexed by internal node indices.
    nodes : pandas.Index
        Node ids.
    directed : bool
        If the graph is directed.
    weighted : bool
        If the graph has weights.
    multigraph : bool
        If duplicated source-target arcs exist.

    Raises
    ------
    ValueError
        If the weights of the arcs that can be travelled are not finite and
        non-negative: a NaN, an inf or a negative weight.

    See Also
    --------
    PandasGraph.from_frame : The graph of a DataFrame of edges.
    """

    def __init__(
        self,
        sources: pd.Series,
        targets: pd.Series,
        *,
        forward: pd.Series | None = None,
        backward: pd.Series | None = None,
        weights: pd.Series | None = None,
        reverse_weights: pd.Series | None = None,
        directed: bool | None = None,
    ):
        if (forward is None) != (backward is None):
            raise ValueError(
                "Give both forward and backward for a directed graph, or neither"
            )
        if directed is False and forward is not None:
            raise ValueError("forward and backward make a directed graph")
        if directed and forward is None:
            forward = np.ones(len(sources), dtype=bool)
            backward = np.zeros(len(sources), dtype=bool)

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
        self.matrix = ss.csr_array((data, (rows, cols)), shape=(size, size))
        logger.debug(
            "%r: %d edges given, %d parallel arcs", self, len(sources), size - n
        )

    def __len__(self) -> int:
        """Number of nodes"""
        return self._n_real

    def __contains__(self, node) -> bool:
        return node in self._node_index

    def __repr__(self) -> str:
        kind = "directed" if self.directed else "undirected"
        # a parallel arc goes through a dummy node: two entries of the matrix
        arcs = self.matrix.nnz - (self.matrix.shape[0] - self._n_real)
        return f"{type(self).__name__}({len(self)} nodes, {arcs} arcs, {kind})"

    @classmethod
    def from_frame(
        cls,
        df: pd.DataFrame,
        source: str | pd.Series | ArrayLike = "source",
        target: str | pd.Series | ArrayLike = "target",
        *,
        forward: str | pd.Series | ArrayLike | None = None,
        backward: str | pd.Series | ArrayLike | None = None,
        weights: str | pd.Series | ArrayLike | None = None,
        reverse_weights: str | pd.Series | ArrayLike | None = None,
        directed: bool | None = None,
        mask: str | pd.Series | ArrayLike | None = None,
    ) -> "PandasGraph":
        """Create a graph from a DataFrame of edges, one row per edge.

        Each argument but `df` and `directed` is a column name, a Series with
        the index of `df` or an array.

        Parameters
        ----------
        df : pandas.DataFrame
            Edges.
        source, target : str, pandas.Series or array-like
            Node ids.
        forward, backward, weights, reverse_weights, directed : optional
            As in `PandasGraph`.
        mask : str, pandas.Series or array-like, optional
            Booleans, keep only these rows.

        Returns
        -------
        PandasGraph
        """
        if not isinstance(df, pd.DataFrame):
            raise TypeError("df must be a DataFrame")
        values = {
            name: _column_values(df, value, name)
            for name, value in (
                ("sources", source),
                ("targets", target),
                ("forward", forward),
                ("backward", backward),
                ("weights", weights),
                ("reverse_weights", reverse_weights),
            )
        }
        if mask is not None:
            keep = _column_values(df, mask, "mask")
            keep = keep.fillna(False).astype(bool).to_numpy()
            values = {k: v if v is None else v.loc[keep] for k, v in values.items()}
        return cls(**values, directed=directed)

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

    def to_internal(self, ids: pd.Series | ArrayLike | None) -> np.ndarray:
        """Convert node ids to internal indices.

        A dense table is used for small non-negative integer ids, a hash
        lookup otherwise.

        Parameters
        ----------
        ids : array-like, pandas.Series or pandas.Index, optional
            Node ids.

        Returns
        -------
        numpy.ndarray
            Internal indices, int64; None if `ids` is None.

        Raises
        ------
        ValueError
            If an id is not a node of the graph.
        """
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
        self, ids: pd.Series | ArrayLike | None, *, guard=None
    ) -> np.ndarray:
        """Convert internal indices to node ids.

        Parameters
        ----------
        ids : array-like, pandas.Series or pandas.Index, optional
            Internal indices.
        guard : optional
            A value kept unchanged, such as -1 for a missing index.

        Returns
        -------
        numpy.ndarray
            Node ids; None if `ids` is None.
        """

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
        return pd.Series(
            data=values[: self._n_real],
            index=pd.Index(self._external_map, name="node"),
        )

    # ----------------------------------------------------------------------------------
    # Graph properties

    @property
    def nodes(self) -> pd.Index:
        """Index "node" of the node ids, in order of first appearance in the
        edges."""
        return pd.Index(self._external_map, name="node")

    def edges(
        self, *, source_name: str = "source", target_name: str = "target"
    ) -> pd.DataFrame:
        """Source and target pairs, one per arc.

        In a directed graph, a two-way edge gives both directions.

        Parameters
        ----------
        source_name, target_name : str
            Names of the columns.

        Returns
        -------
        pandas.DataFrame
            Node ids of the source and target of each arc.
        """
        _source, _target = csr_to_source_target(self.matrix)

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
        """Number of arcs of each node, in and out.

        Returns
        -------
        pandas.Series
            Degrees indexed by node id.
        """
        inn, out = self._csr_degrees()
        return self._node_series(inn + out)

    def _csr_degrees(self) -> tuple[np.ndarray, np.ndarray]:
        """Return (in_degree, out_degree) as dense arrays over all internal nodes.

        Uses the CSR structure directly: out-degree = row lengths (indptr diff),
        in-degree = column-index histogram (bincount). Both are O(nnz) and avoid
        the O(nnz log nnz) np.unique used by the old csr_to_source_target path.
        """
        n = self.matrix.shape[0]
        out = np.diff(self.matrix.indptr)
        inn = np.bincount(self.matrix.indices, minlength=n)
        return inn, out

    def in_out_degree(self) -> tuple[pd.Series, pd.Series]:
        """In and out degrees of each node.

        In an undirected graph, each edge is counted once, from its source to
        its target.

        Returns
        -------
        in_degree, out_degree : pandas.Series
            Degrees indexed by node id.
        """
        inn, out = self._csr_degrees()
        return self._node_series(inn), self._node_series(out)

    def in_degree(self) -> pd.Series:
        """Number of arcs ending at each node.

        Returns
        -------
        pandas.Series
            Degrees indexed by node id.
        """
        inn, _ = self._csr_degrees()
        return self._node_series(inn)

    def out_degree(self) -> pd.Series:
        """Number of arcs starting at each node.

        Returns
        -------
        pandas.Series
            Degrees indexed by node id.
        """
        _, out = self._csr_degrees()
        return self._node_series(out)

    def deadends(self) -> pd.Index:
        """Dead-end nodes: nodes with a single arc, in or out.

        In a directed graph, a two-way cul-de-sac has two arcs.

        Returns
        -------
        pandas.Index
            Node ids, named "node".
        """
        deg = self.degree()
        return deg.index[deg.to_numpy() == 1]

    # ----------------------------------------------------------------------------------
    # Algorithms
    # Connected components

    def components(self, connection: str = "weak") -> pd.Series:
        """Connected component of each node.

        Parameters
        ----------
        connection : {"weak", "strong"}, default "weak"
            Weakly connected components (the edges read both ways), or strongly
            connected components of a directed graph (each node reaches every
            other node of its component along the edges); both are the same for
            an undirected graph.

        Returns
        -------
        pandas.Series
            Component ids indexed by node id, sorted by node id.
        """
        if connection not in ("weak", "strong"):
            raise ValueError('connection must be "weak" or "strong"')
        _, comp = sc.connected_components(
            self.matrix, self.directed, connection=connection, return_labels=True
        )
        return self._node_series(values=comp).sort_index()

    def component_deadends(self, *, components: pd.Series | None = None) -> pd.Series:
        """Dead-end nodes of each component.

        Parameters
        ----------
        components : pandas.Series, optional
            Component id of each node, as given by `components`, computed if
            None.

        Returns
        -------
        pandas.Series
            Series "node" of lists of dead-end node ids, indexed by component
            id ("component"). Components without dead ends are left out.
        """
        comp = self.components() if components is None else components
        ends = self.deadends()
        res = pd.Series(ends, index=comp.loc[ends].to_numpy(), name="node")
        res.index.name = "component"
        return res.groupby(level=0).agg(list)

    # ----------------------------------------------------------------------------------
    # Dijkstra

    # memory used at once by the results of dijkstra: one row of distances, and
    # of predecessors for paths, per source of a chunk
    _CHUNK_BYTES = 256 * 2**20
    # sources searched at once with a limit, in the part of the graph they reach
    _LOCAL_SOURCES = 128

    def _chunk_size(self, chunk_size: int | None, row_bytes: int) -> int:
        """Number of sources computed at once: chunk_size, or as many as fit
        in _CHUNK_BYTES with row_bytes per node of a source's row"""
        if chunk_size is None:
            return max(1, self._CHUNK_BYTES // (self.matrix.shape[0] * row_bytes))
        if chunk_size < 1:
            raise ValueError("chunk_size must be at least 1")
        return int(chunk_size)

    def _pair_chunks(self, index: pd.MultiIndex, chunk_size: int):
        """Split pairs by chunks of their sources, without padding: the first
        index level is the source, the second the target.

        Yields, for each chunk, a tuple of:
            the internal indices of the chunk's sources
            the positions of the chunk's pairs in index
            the row of each pair's source in the chunk
            the internal index of each pair's target
        """
        if len(index) == 0:
            return

        codes, sources = pd.factorize(index.get_level_values(0).to_numpy())
        sources = self.to_internal(np.asarray(sources))
        targets = self.to_internal(index.get_level_values(1).to_numpy())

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

    def _within(self, sources: np.ndarray, limit: float) -> np.ndarray:
        """Internal indices, sorted, of the nodes within limit of any source"""
        near = sc.dijkstra(
            self.matrix,
            directed=self.directed,
            indices=sources,
            limit=limit,
            min_only=True,
        )
        return np.flatnonzero(np.isfinite(near))

    def _dijkstra(
        self,
        sources: np.ndarray,
        limit: float,
        predecessors: bool,
        matrix: ss.csr_array | None = None,
    ):
        """Distances, and predecessors if asked, from sources: one row each.
        Sources are rows of matrix, the graph by default"""
        res = sc.dijkstra(
            self.matrix if matrix is None else matrix,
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
    def _limit(limit: float | None) -> float:
        """Maximum cost of a limit that is None (no limit) or a number"""
        if limit is None:
            return np.inf
        if isinstance(limit, (int, float, np.integer, np.floating)) and not isinstance(
            limit, bool
        ):
            if not limit >= 0:
                raise ValueError(f"limit must be non-negative, not {limit}")
            return float(limit)
        raise ValueError(f"limit must be None or a non-negative number, not {limit!r}")

    @staticmethod
    def _per_item(limit: pd.Series, index: pd.Index) -> np.ndarray:
        """Maxima of limit for each entry of index: a Series with the same
        index, or with unique labels covering it"""
        if limit.index.equals(index):
            values = limit.to_numpy(dtype=np.float64, na_value=np.nan)
        elif limit.index.is_unique:
            values = limit.reindex(index).to_numpy(dtype=np.float64, na_value=np.nan)
        else:
            raise ValueError("limit must have the index of the pairs or starts")
        if not (np.isfinite(values) & (values >= 0)).all():
            raise ValueError(
                "limit must have a finite, non-negative value for every pair or start"
            )
        return values

    @staticmethod
    def _limit_groups(keys: np.ndarray, maxima: np.ndarray):
        """Groups of entries whose key (a source or a start) has a similar
        maximum, so that dijkstra stops early for small maxima.

        Yields the positions of each group, and its largest maximum"""
        if len(keys) == 0:
            return
        codes, _ = pd.factorize(keys)
        key_max = np.zeros(codes.max() + 1 if len(codes) else 0)
        np.maximum.at(key_max, codes, maxima)
        # bins of the same width, one only if the maxima are equal
        low, width = key_max.min(), np.ptp(key_max)
        count = min(25, len(key_max))
        bins = (key_max - low) / (width or 1) * count
        group = np.minimum(bins.astype(np.int64), count - 1)[codes]
        for g in np.unique(group):
            pos = np.flatnonzero(group == g)
            yield pos, float(maxima[pos].max())

    def _pair_arguments(self, pairs, limit):
        """Pairs index, maxima of each pair (None) and limit"""
        if not isinstance(pairs, pd.MultiIndex) or pairs.nlevels != 2:
            raise TypeError("pairs must be a MultiIndex of (source, target) node ids")
        if isinstance(limit, pd.Series):
            return pairs, self._per_item(limit, pairs), np.inf
        return pairs, None, self._limit(limit)

    def _base_shortest(
        self,
        index: pd.MultiIndex,
        maxima: np.ndarray | None,
        limit: float,
        chunk_size: int | None,
        paths: bool,
    ):
        """Costs, and paths if asked, of the pairs of index.

        Returns the positions of the pairs kept, their costs, and their paths
        as a pyarrow list array (None without paths). Without paths and
        without limit, every pair is kept, at an inf cost if out of reach."""
        # distances, and predecessors: 8 (+ 4) bytes per node of a row
        size = self._chunk_size(chunk_size, 12 if paths else 8)
        # with a limit, a few sources at once in the part of the graph they
        # reach: short rows, and few nodes when the sources are close
        local = np.isfinite(limit)
        if local and chunk_size is None:
            size = min(size, self._LOCAL_SOURCES)
        matrix, place = self.matrix, None
        if local:
            place = np.full(matrix.shape[0], -1, dtype=np.int64)
        cost = np.full(len(index), np.inf)
        positions, nodes, counts = [], [], []
        for sources, pos, rows, targets in self._pair_chunks(index, size):
            if local:
                near = self._within(sources, limit)
                place[near] = np.arange(len(near))
                sources, targets = place[sources], place[targets]
                place[near] = -1
                reached = targets >= 0
                pos, rows, targets = pos[reached], rows[reached], targets[reached]
                matrix = self.matrix[near][:, near]
            if paths:
                dist, pred = self._dijkstra(sources, limit, True, matrix)
            else:
                dist = self._dijkstra(sources, limit, False, matrix)
            d = dist[rows, targets]
            cost[pos] = d
            del dist
            if not paths:
                continue

            # walk back only the pairs that are kept
            keep = np.isfinite(d)
            if maxima is not None:
                keep &= d <= maxima[pos]
            pos, rows, targets = pos[keep], rows[keep], targets[keep]
            path, count = self._walk_paths(pred, rows, targets)
            del pred
            if local:
                path = near[path]
            if self.multigraph:
                # drop the dummy nodes of parallel edges
                pair_id = np.repeat(np.arange(len(count)), count)
                real = path < self._n_real
                path = path[real]
                count = np.bincount(pair_id[real], minlength=len(count))
            positions.append(pos)
            nodes.append(self.to_external(path))
            counts.append(count)

        if not paths:
            if maxima is not None:
                keep = cost <= maxima
            elif np.isfinite(limit):
                keep = cost <= limit
            else:
                keep = np.ones(len(cost), dtype=bool)
            pos = np.flatnonzero(keep)
            return pos, cost[pos], None

        empty = np.zeros(0, np.int64)
        pos = np.concatenate(positions) if positions else empty
        lists = self._list_array(
            np.concatenate(nodes) if nodes else empty,
            np.concatenate(counts) if counts else empty,
        )
        order = np.argsort(pos, kind="stable")
        return pos[order], cost[pos[order]], lists.take(pa.array(order))

    def _shortest(self, pairs, limit, chunk_size, paths: bool):
        """DataFrame of costs, and paths if asked, of the pairs kept"""
        index, maxima, scalar = self._pair_arguments(pairs, limit)
        if maxima is None:
            pos, cost, lists = self._base_shortest(
                index, None, scalar, chunk_size, paths
            )
        else:
            parts = []
            sources = index.get_level_values(0).to_numpy()
            for group, group_max in self._limit_groups(sources, maxima):
                p, c, li = self._base_shortest(
                    index[group], maxima[group], group_max, chunk_size, paths
                )
                parts.append((group[p], c, li))
            pos = np.concatenate([p for p, _, _ in parts] or [np.zeros(0, np.int64)])
            cost = np.concatenate([c for _, c, _ in parts] or [np.zeros(0)])
            lists = None
            if paths:
                lists = pa.concat_arrays(
                    [li for _, _, li in parts] or [self._list_array([], [])]
                )
            # back to the order of the pairs
            order = np.argsort(pos, kind="stable")
            pos, cost = pos[order], cost[order]
            if paths:
                lists = lists.take(pa.array(order))

        result_index = index[pos]
        columns = {"cost": cost}
        if paths:
            columns["path"] = pd.arrays.ArrowExtensionArray(lists)
        return pd.DataFrame(columns, index=result_index)

    def shortest_paths(
        self,
        pairs: pd.MultiIndex,
        *,
        limit: float | pd.Series | None = None,
        chunk_size: int | None = None,
    ) -> pd.DataFrame:
        """Costs and paths between pairs of nodes.

        Parameters
        ----------
        pairs : pandas.MultiIndex
            Node ids, sources on the first level and targets on the second.
            With a limit, faster when close sources follow each other.
        limit : float or pandas.Series, optional
            None for no limit, a number for the same maximum cost for every
            pair, or a Series of maxima with the index of `pairs`.
        chunk_size : int, optional
            Number of sources computed at once, by default as many as fit in
            256 MiB, and at most 128 with a limit.

        Returns
        -------
        pandas.DataFrame
            The pairs kept as index, in their order, and columns cost, and
            path as a pyarrow list of node ids from source to target. Pairs
            without a path, or further apart than their limit, are dropped.

        See Also
        --------
        shortest_distances : Costs only, faster.
        """
        return self._shortest(pairs, limit, chunk_size, True)

    def shortest_distances(
        self,
        pairs: pd.MultiIndex,
        *,
        limit: float | pd.Series | None = None,
        chunk_size: int | None = None,
    ) -> pd.DataFrame:
        """Costs between pairs of nodes.

        Parameters
        ----------
        pairs : pandas.MultiIndex
            Node ids, sources on the first level and targets on the second.
            With a limit, faster when close sources follow each other.
        limit : float or pandas.Series, optional
            None for no limit, a number for the same maximum cost for every
            pair, or a Series of maxima with the index of `pairs`.
        chunk_size : int, optional
            Number of sources computed at once, by default as many as fit in
            256 MiB, and at most 128 with a limit.

        Returns
        -------
        pandas.DataFrame
            The pairs as index, in their order, and a column cost. Without
            limit, pairs without a path have an inf cost; with a limit, pairs
            further apart are dropped.

        Examples
        --------
        >>> import pandas as pd
        >>> from pandasgraph import PandasGraph
        >>> graph = PandasGraph(pd.Series([0, 1, 2]), pd.Series([1, 2, 3]))
        >>> pairs = pd.MultiIndex.from_tuples([(0, 3), (2, 1)])
        >>> graph.shortest_distances(pairs)["cost"].tolist()
        [3.0, 1.0]
        """
        return self._shortest(pairs, limit, chunk_size, False)

    def _base_isochrones(
        self,
        internal: np.ndarray,
        limit: float,
        maxima: np.ndarray | None,
        chunk_size: int | None,
    ):
        """Costs from starts to the nodes reached within limit, and within
        each start's maximum if given.

        Returns the position of the start, the internal node and the cost of
        each reached pair, without multigraph dummy nodes"""
        size = self._chunk_size(chunk_size, 8)
        rows, cols, costs = [], [], []
        for start in range(0, len(internal), size):
            dist = self._dijkstra(
                internal[start : start + size], limit, predecessors=False
            )
            if maxima is not None:
                dist[dist > maxima[start : start + size].reshape(-1, 1)] = np.inf
            r, c = np.nonzero(np.isfinite(dist))
            rows.append(r + start)
            cols.append(c)
            costs.append(dist[r, c])
            # free the chunk's matrix before computing the next one
            del dist

        empty = np.zeros(0, np.int64)
        rows = np.concatenate(rows) if rows else empty
        cols = np.concatenate(cols) if cols else empty
        costs = np.concatenate(costs) if costs else np.zeros(0)
        if self.multigraph:
            real = cols < self._n_real
            rows, cols, costs = rows[real], cols[real], costs[real]
        return rows, cols, costs

    def isochrones(
        self,
        starts: pd.Index | ArrayLike,
        *,
        limit: float | pd.Series | None = None,
        chunk_size: int | None = None,
    ) -> pd.Series:
        """Costs from start nodes to every node they reach.

        Parameters
        ----------
        starts : array-like or pandas.Index
            Start node ids.
        limit : float or pandas.Series, optional
            None for no limit, a number for the same maximum cost from every
            start, or a Series of maxima indexed by start ids.
        chunk_size : int, optional
            Number of starts computed at once, by default as many as fit in
            256 MiB.

        Returns
        -------
        pandas.Series
            Series "cost" with a start / node MultiIndex of node ids, each
            start included at cost 0, in the order of `starts`.

        Raises
        ------
        TypeError
            If `starts` is a Series: its values could be taken for costs.
        """
        if isinstance(starts, pd.Series):
            # the values of a Series could be taken for costs, as in 0.x
            raise TypeError(
                "starts are node ids: give a list, an array or an Index, "
                "and their maxima as a Series limit"
            )
        ids = self._as_array(starts)
        internal = self.to_internal(ids)
        maxima = None
        if isinstance(limit, pd.Series):
            maxima = self._per_item(limit, pd.Index(ids))
            limit = None
        scalar = self._limit(limit)

        if maxima is None:
            rows, cols, costs = self._base_isochrones(
                internal, scalar, None, chunk_size
            )
        else:
            parts = []
            for group, group_max in self._limit_groups(ids, maxima):
                r, c, d = self._base_isochrones(
                    internal[group], group_max, maxima[group], chunk_size
                )
                parts.append((group[r], c, d))
            empty = np.zeros(0, np.int64)
            rows = np.concatenate([p[0] for p in parts] or [empty])
            order = np.argsort(rows, kind="stable")
            rows = rows[order]
            cols = np.concatenate([p[1] for p in parts] or [empty])[order]
            costs = np.concatenate([p[2] for p in parts] or [np.zeros(0)])[order]

        index = pd.MultiIndex.from_arrays(
            [ids[rows], self.to_external(cols)], names=["start", "node"]
        )
        return pd.Series(costs, index=index, name="cost")

    # ----------------------------------------------------------------------------------
    # Reach: best cost of every node from several starts

    @cached_property
    def _reach_graph(self) -> ss.csr_array:
        """The graph as a directed matrix: both arcs of an undirected edge, and
        the cheapest of parallel arcs"""
        if self.directed:
            return self.matrix

        coo = self.matrix.tocoo()
        rows = np.r_[coo.row, coo.col]
        cols = np.r_[coo.col, coo.row]
        data = np.r_[coo.data, coo.data]
        # cheapest first, then keep the first arc of each (row, col)
        order = np.lexsort((data, cols, rows))
        rows, cols, data = rows[order], cols[order], data[order]
        first = np.r_[True, (rows[1:] != rows[:-1]) | (cols[1:] != cols[:-1])]
        n = self.matrix.shape[0]
        return ss.csr_array((data[first], (rows[first], cols[first])), shape=(n, n))

    @cached_property
    def _reach_graph_reversed(self) -> ss.csr_array:
        """_reach_graph with every arc reversed: a search on it gives the costs
        from each node to its sources. The same matrix if undirected"""
        if not self.directed:
            return self._reach_graph
        return self._reach_graph.T.tocsr()

    def _search_graph(self, direction: str) -> ss.csr_array:
        """The graph searched from the starts: as is for direction "to", with
        arcs reversed for "from" """
        return self._reach_graph_reversed if direction == "from" else self._reach_graph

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
        n = self.matrix.shape[0]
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
        return np.arange(self.matrix.shape[0]) < self._n_real

    def reach(
        self,
        starts: pd.Series,
        *,
        limit: float | None = None,
        direction: str = "to",
        chunk_size: int | None = None,
    ) -> pd.Series:
        """Lowest cost of every node reached from several starts.

        A node's cost is the lowest, over the starts, of the start's cost plus
        the distance from the start to the node: each search starts from all
        its starts at once.

        Parameters
        ----------
        starts : pandas.Series
            Start costs (finite, >= 0), indexed by node ids for one search, or
            by (group, node) ids for one search per group. A start repeated in
            a search keeps its lowest cost.
        limit : float, optional
            None for no limit, or the maximum cost of a node, start cost
            included.
        direction : {"to", "from"}
            "to" (default) for the cost from the starts to each node, "from"
            for the cost from each node to the starts, such as the time to the
            nearest equipment on a directed graph. The same on an undirected
            graph.
        chunk_size : int, optional
            Number of groups computed at once, by default as many as fit in
            256 MiB.

        Returns
        -------
        pandas.Series
            Series "cost" indexed by node ids, or by (group, node) ids,
            ordered by group, in order of first appearance, then by node id.
            Starts are included at their cost if it is within `limit`.

        See Also
        --------
        reach_table : Costs computed once, combined with many start costs.
        reach_k : The k nearest starts of every node.

        Examples
        --------
        >>> import pandas as pd
        >>> from pandasgraph import PandasGraph
        >>> graph = PandasGraph(pd.Series([0, 1, 2]), pd.Series([1, 2, 3]))
        >>> graph.reach(pd.Series([0.0, 0.5], index=[0, 3]), limit=2).to_dict()
        {0: 0.0, 1: 1.0, 2: 1.5, 3: 0.5}
        """
        direction = check_direction(direction)
        limit = self._limit(limit)
        codes, labels, nodes, costs, names = self._start_costs(starts)
        internal = self.to_internal(nodes)
        empty = np.zeros(0, dtype=np.int64)
        if len(internal) == 0:
            return self._reach_series(empty, labels, empty, np.zeros(0), names)

        # one virtual source per group, with an arc to each of its starts
        codes, internal, costs = self._lowest_per_node(codes, internal, costs)
        graph = self._search_graph(direction)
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
        starts: pd.Index | ArrayLike,
        limit: float | None,
        *,
        direction: str = "to",
        chunk_size: int | None = None,
    ) -> "ReachTable":
        """Costs from each start to the nodes it reaches within limit, to be
        combined many times with start costs by `ReachTable.combine`.

        Parameters
        ----------
        starts : array-like or pandas.Index
            Node ids, duplicates are computed once.
        limit : float or None
            Maximum cost stored, None for no limit.
        direction : {"to", "from"}
            "to" for costs from each start to the nodes, "from" for costs from
            each node to the starts, as in `reach`.
        chunk_size : int, optional
            Number of starts computed at once, by default as many as fit in
            256 MiB.

        Returns
        -------
        ReachTable
        """
        return ReachTable(
            self,
            starts,
            limit,
            direction=check_direction(direction),
            chunk_size=chunk_size,
        )

    def reach_k(
        self,
        starts: pd.Series,
        *,
        k: int = 1,
        limit: float | None = None,
        direction: str = "to",
        engine: str = "scipy",
        precompute: bool | float | None = None,
        memory: float | int = 0.1,
        chunk_size: int | None = None,
    ) -> pd.DataFrame:
        """The k nearest starts of every node, and their costs.

        As pandana nearest_pois: the 3 nearest pharmacies, the nearest school
        of each type... A node's cost to a start is the start's cost plus the
        distance from the start to the node, or from the node to the start
        with direction="from".

        Parameters
        ----------
        starts : pandas.Series
            Start costs (finite, >= 0), indexed by node ids, or by (group,
            node) ids for the nearest starts of each group. A start repeated
            in a group keeps its lowest cost.
        k : int
            Number of nearest starts of each node.
        limit : float, optional
            None for no limit, or the maximum cost, start cost included.
        direction : {"to", "from"}
            "to" (default) for the cost from the starts to each node, "from"
            for the cost from each node to the starts, such as the time to the
            nearest equipment on a directed graph. The same on an undirected
            graph.
        engine : {"scipy", "pandana"}
            "scipy" (one Dijkstra per group for k = 1, per start for k > 1)
            or "pandana" (optional dependency, AGPL-3.0: needs a finite limit
            and start costs of 0, truncates each arc weight to 0.001).
        precompute, memory : optional
            pandana only, as in `aggregate`.
        chunk_size : int, optional
            scipy with k > 1 only, number of starts computed at once, by
            default as many as fit in 256 MiB.

        Returns
        -------
        pandas.DataFrame
            Indexed by [group,] node and rank (1 for the nearest), with
            columns start (node id of the start) and cost, ordered by group,
            in order of first appearance, node id and rank. Ties are ranked by
            start id. A node with fewer than k starts within `limit` has fewer
            rows, a node without any has none.
        """
        return _reach_k(
            self,
            starts,
            k=k,
            limit=limit,
            direction=check_direction(direction),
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
        *,
        agg: str = "sum",
        decay: str = "flat",
        direction: str = "from",
        engine: str = "scipy",
        precompute: bool | float | None = None,
        memory: float | int = 0.1,
        chunk_size: int | None = None,
    ) -> pd.Series | pd.DataFrame:
        """Aggregate, for every node, the values of the nodes within distance.

        Jobs reachable in 30 minutes, shops within 500 m...

        Parameters
        ----------
        values : pandas.Series or pandas.DataFrame
            Numbers indexed by node ids, several rows may have the same node.
            NaN are ignored.
        distance : float or list of float
            Maximum distance, included, or a list of distances computed at
            once.
        agg : {"sum", "count", "mean", "min", "max"}
            Aggregation.
        decay : {"flat", "linear", "exp", "exponential"}
            Weight of a value at distance d within radius D, for sum and mean
            only: "flat" (1), "linear" (1 - d / D) or "exp" ("exponential",
            exp(-d / D)). mean is the mean of the weighted values, as in
            pandana, not a weighted mean.
        direction : {"from", "to"}
            "from" for the values reached from each node, "to" for the values
            that reach each node. Same results if undirected.
        engine : {"scipy", "pandana"}
            "scipy" (exact, one Dijkstra per node with values) or "pandana"
            (optional dependency, AGPL-3.0, multithreaded). pandana truncates
            each arc weight to 0.001 and stores values as float32: use units
            such as seconds or meters. Arcs of weight 0 count 0.001.
        precompute : float or bool, optional
            pandana only, distance of the ranges cached for every node, which
            speeds up aggregations up to that distance. None estimates the
            largest one, at most `distance`, that fits in memory; False does
            not precompute.
        memory : float or int
            pandana only, budget of the precompute estimate: a float in
            (0, 1] is a fraction of the total memory (of the machine, not of a
            container), an int a number of bytes.
        chunk_size : int, optional
            scipy only, number of nodes with values computed at once, by
            default as many as fit in 256 MiB.

        Returns
        -------
        pandas.Series or pandas.DataFrame
            For every node, indexed by node id: a Series for a Series of
            values and one distance, otherwise a DataFrame with one column per
            value column, per distance, or per (column, distance). Nodes
            without any value get 0 for sum and count, NaN for mean, min and
            max.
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

    Built by `PandasGraph.reach_table`, the table is computed once: `combine`
    then gives, for any start costs, the same lowest costs as
    `PandasGraph.reach`, without a new search. Costs are stored as float32.

    Parameters
    ----------
    graph : PandasGraph
        The graph searched.
    starts, limit, direction, chunk_size
        As in `PandasGraph.reach_table`.

    Attributes
    ----------
    graph : PandasGraph
        The graph searched.
    starts : pandas.Index
        Start node ids, named "start".
    limit : float
        Maximum cost stored, inf without limit.
    direction : {"to", "from"}
        "to" for costs from each start to the nodes, "from" for costs from
        each node to its start.
    offsets : numpy.ndarray
        int64, the nodes reached from ``starts[i]`` are
        ``nodes[offsets[i]:offsets[i + 1]]``.
    nodes : numpy.ndarray
        Internal indices of the reached nodes, int32 below 2**31 nodes.
    costs : numpy.ndarray
        float32, cost of each reached node from its start.
    """

    def __init__(
        self,
        graph: PandasGraph,
        starts: pd.Index | ArrayLike,
        limit: float | None,
        *,
        direction: str = "to",
        chunk_size: int | None = None,
    ):
        self.graph = graph
        self.limit = graph._limit(limit)
        self.direction = check_direction(direction)
        ids = pd.unique(np.asarray(starts))
        if len(ids) == 0:
            # an empty list gives float ids
            ids = ids.astype(np.int64)
        self.starts = pd.Index(ids, name="start")
        internal = graph.to_internal(ids)

        n = graph.matrix.shape[0]
        node_type = np.int32 if n < 2**31 else np.int64
        size = graph._chunk_size(chunk_size, 8)
        real = graph._real_nodes()

        search = graph._search_graph(self.direction)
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
        """Memory used by the offsets, nodes and costs arrays, in bytes."""
        return self.offsets.nbytes + self.nodes.nbytes + self.costs.nbytes

    def combine(
        self,
        starts: pd.Series,
        *,
        limit: float | None = None,
        cap: float | None = None,
    ) -> pd.Series:
        """Lowest cost of every node reached from several starts, as
        `PandasGraph.reach`, from the costs of the table.

        A node's cost is the lowest, over the starts, of the start's cost plus
        the table cost from the start to the node, if the table cost is within
        `cap` and the total within `limit`. With `limit` at most the table
        limit and no `cap`, the result is the one of `PandasGraph.reach`, up
        to float32 rounding.

        Parameters
        ----------
        starts : pandas.Series
            Start costs (finite, >= 0), indexed by start node ids for one
            search, or by (group, start) ids for one search per group. Every
            start must be in the table.
        limit : float, optional
            None for no limit, or the maximum cost of a node, start cost
            included.
        cap : float, optional
            Maximum table cost from a start, by default the table limit.

        Returns
        -------
        pandas.Series
            Series "cost" indexed by node ids, or by (group, node) ids,
            ordered by group, in order of first appearance, then by node id.

        Raises
        ------
        ValueError
            If `cap` is above the table limit, or a start is not in the table.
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
        """Table costs.

        Returns
        -------
        pandas.Series
            Series "cost" of float64, indexed by (start, node) ids, in table
            order.
        """
        counts = np.diff(self.offsets)
        index = pd.MultiIndex.from_arrays(
            [self.starts.repeat(counts), self.graph.to_external(self.nodes)],
            names=["start", "node"],
        )
        return pd.Series(self.costs.astype(np.float64), index=index, name="cost")
