"""Aggregation of node values within a distance of every node (accessibility).

Two engines give the same results, up to rounding:
    - scipy (default): one Dijkstra from each node with values, exact
    - pandana (optional, AGPL-3.0): multithreaded C++, faster for many nodes with
      values or short distances
"""

from __future__ import annotations

import os
import sys
import warnings
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import scipy.sparse as ss
import scipy.sparse.csgraph as sc

if TYPE_CHECKING:
    from pandasgraph.pandasgraph import PandasGraph

AGGS = ("sum", "count", "mean", "min", "max")
DECAYS = {"flat": "flat", "linear": "linear", "exp": "exp", "exponential": "exp"}
DIRECTIONS = ("from", "to")
ENGINES = ("scipy", "pandana")

# memory of one (node, reached node) pair stored by pandana precompute, measured
# with pandana 0.8.1
PAIR_BYTES = 11
# nodes sampled to estimate the number of nodes within a distance
SAMPLE_SIZE = 64
# budget when the total memory is unknown
FALLBACK_MEMORY = 2**30


# -------------------------------------------------------------------------------------
# Memory budget


def total_memory() -> int | None:
    """Total physical memory in bytes, None if unknown"""
    try:
        return os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
    except (AttributeError, ValueError, OSError):
        pass
    if sys.platform == "win32":
        try:
            import ctypes

            class _MemoryStatus(ctypes.Structure):
                _fields_ = [
                    ("dwLength", ctypes.c_ulong),
                    ("dwMemoryLoad", ctypes.c_ulong),
                    ("ullTotalPhys", ctypes.c_ulonglong),
                    ("ullAvailPhys", ctypes.c_ulonglong),
                    ("ullTotalPageFile", ctypes.c_ulonglong),
                    ("ullAvailPageFile", ctypes.c_ulonglong),
                    ("ullTotalVirtual", ctypes.c_ulonglong),
                    ("ullAvailVirtual", ctypes.c_ulonglong),
                    ("ullAvailExtendedVirtual", ctypes.c_ulonglong),
                ]

            status = _MemoryStatus()
            status.dwLength = ctypes.sizeof(_MemoryStatus)
            if ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status)):
                return int(status.ullTotalPhys)
        except Exception:
            return None
    return None


def memory_budget(memory: float | int) -> int:
    """Bytes of a memory budget: a float in (0, 1] is a fraction of the total
    memory (1 GiB if unknown), an int is a number of bytes"""
    if isinstance(memory, bool):
        raise ValueError("memory must be a fraction in (0, 1] or a number of bytes")
    if isinstance(memory, (float, np.floating)):
        if not 0 < memory <= 1:
            raise ValueError("memory as a float must be a fraction in (0, 1]")
        total = total_memory()
        return int(memory * (FALLBACK_MEMORY if total is None else total))
    if isinstance(memory, (int, np.integer)):
        if memory < 1:
            raise ValueError("memory as an int must be a positive number of bytes")
        return int(memory)
    raise ValueError("memory must be a fraction in (0, 1] or a number of bytes")


# -------------------------------------------------------------------------------------
# Arguments


def _check_choice(value: str, choices, name: str) -> None:
    if value not in choices:
        raise ValueError(f"{name} must be one of {list(choices)}, not {value!r}")


def _distances(distance) -> np.ndarray:
    """Distances as a 1D float array: finite, non-negative and unique"""
    if isinstance(distance, bool):
        raise ValueError("distance must be a number or a list of numbers")
    arr = np.atleast_1d(np.asarray(distance, dtype=np.float64))
    if arr.ndim != 1 or len(arr) == 0:
        raise ValueError("distance must be a number or a list of numbers")
    if not (np.isfinite(arr) & (arr >= 0)).all():
        raise ValueError("distances must be finite and non-negative")
    if len(np.unique(arr)) != len(arr):
        raise ValueError("distances must be unique")
    return arr


def _value_frame(values: pd.Series | pd.DataFrame) -> pd.DataFrame:
    """values as a DataFrame of floats, NaN for missing values"""
    if isinstance(values, pd.Series):
        frame = values.to_frame(0 if values.name is None else values.name)
    elif isinstance(values, pd.DataFrame):
        frame = values
    else:
        raise TypeError("values must be a Series or a DataFrame")
    if isinstance(frame.index, pd.MultiIndex):
        raise ValueError("values must be indexed by node ids")
    if frame.columns.has_duplicates:
        raise ValueError("values columns must be unique")
    data = frame.to_numpy(dtype=np.float64, na_value=np.nan)
    if np.isinf(data).any():
        raise ValueError("values must be finite, NaN are ignored")
    return pd.DataFrame(data, index=frame.index, columns=frame.columns)


def _value_nodes(graph: PandasGraph, frame: pd.DataFrame) -> np.ndarray:
    """Internal indices of the rows of frame, which must be real nodes"""
    ids = frame.index.to_numpy()
    if len(ids) == 0:
        return np.zeros(0, dtype=np.int64)
    internal = graph.to_internal(ids)
    real = graph._real_nodes()
    if real is not None and not real[internal].all():
        unknown = pd.unique(ids[~real[internal]])[:5]
        raise ValueError(f"Nodes not in graph: {unknown.tolist()}")
    return internal


class _NodeValues:
    """Values grouped by internal node: one row per node with a value, one
    column per value column"""

    def __init__(self, internal: np.ndarray, frame: pd.DataFrame):
        grouped = pd.DataFrame(frame.to_numpy(), index=internal).groupby(level=0)
        self.nodes = grouped.size().index.to_numpy(dtype=np.int64)
        self.sums = grouped.sum().to_numpy(dtype=np.float64)
        self.counts = grouped.count().to_numpy(dtype=np.float64)
        self.mins = grouped.min().to_numpy(dtype=np.float64)
        self.maxs = grouped.max().to_numpy(dtype=np.float64)

    def __len__(self) -> int:
        return len(self.nodes)


def _decay_weights(dist: np.ndarray, radius: float, decay: str) -> np.ndarray:
    """Weight of a value at each distance, as in pandana: 1 - d / radius for
    linear, exp(-d / radius) for exp. A radius of 0 does not decay"""
    if decay == "flat" or radius == 0:
        return np.ones_like(dist)
    if decay == "linear":
        return 1 - dist / radius
    return np.exp(-dist / radius)


def _finish(agg: str, sums, counts, mins, maxs) -> np.ndarray:
    """Result of agg from the accumulated arrays, NaN for mean, min and max of
    nodes without any value"""
    if agg == "sum":
        return sums
    if agg == "count":
        return counts
    if agg == "mean":
        with np.errstate(invalid="ignore", divide="ignore"):
            return np.where(counts > 0, sums / counts, np.nan)
    return mins if agg == "min" else maxs


# -------------------------------------------------------------------------------------
# scipy engine


def _scipy_aggregate(
    graph: PandasGraph,
    values: _NodeValues,
    distances: np.ndarray,
    agg: str,
    decay: str,
    direction: str,
    chunk_size: int | None,
) -> np.ndarray:
    """Array of shape (columns, distances, internal nodes)"""
    # "from": a node gets the values it reaches, so search from each node with
    # values on the reversed graph
    if direction == "from":
        search = graph._reach_graph_reversed
    else:
        search = graph._reach_graph
    n = search.shape[0]
    n_cols = values.sums.shape[1]
    # only the arrays agg needs: each one is columns x distances x nodes
    shape = (n_cols, len(distances), n)
    sums = np.zeros(shape) if agg in ("sum", "mean") else None
    counts = np.zeros(shape) if agg in ("count", "mean") else None
    mins = np.full(shape, np.nan) if agg == "min" else None
    maxs = np.full(shape, np.nan) if agg == "max" else None

    # a source row is dense (8 bytes per node), then reached pairs need about
    # 24 bytes each
    size = graph._chunk_size(chunk_size, 32)
    dmax = distances.max()
    for start in range(0, len(values), size):
        dist = sc.dijkstra(
            search,
            directed=True,
            indices=values.nodes[start : start + size],
            limit=dmax,
        )
        dist = np.atleast_2d(dist)
        rows, cols = np.nonzero(np.isfinite(dist))
        reached = dist[rows, cols]
        rows += start
        # free the chunk's matrix before accumulating
        del dist

        for i, radius in enumerate(distances):
            keep = reached <= radius
            r, c, d = rows[keep], cols[keep], reached[keep]
            if agg in ("sum", "mean"):
                weight = _decay_weights(d, radius, decay)
                for j in range(n_cols):
                    sums[j, i] += np.bincount(
                        c, weights=weight * values.sums[r, j], minlength=n
                    )
            if agg in ("count", "mean"):
                for j in range(n_cols):
                    counts[j, i] += np.bincount(
                        c, weights=values.counts[r, j], minlength=n
                    )
            if agg == "min":
                for j in range(n_cols):
                    np.fmin.at(mins[j, i], c, values.mins[r, j])
            if agg == "max":
                for j in range(n_cols):
                    np.fmax.at(maxs[j, i], c, values.maxs[r, j])

    return _finish(agg, sums, counts, mins, maxs)


# -------------------------------------------------------------------------------------
# pandana engine


def _import_pandana():
    try:
        import pandana
    except ImportError as error:
        raise ImportError(
            "engine='pandana' needs pandana: install it, or pandasgraph[pandana] "
            "with pip"
        ) from error
    return pandana


def _pandana_arcs(graph: PandasGraph, direction: str) -> ss.csr_array:
    """Arcs of the pandana network: pandana aggregates the values reached from
    each node, so the reversed graph for direction "to".

    pandana counts arcs of weight 0 as 0.001: the dummy nodes of a multigraph,
    joined by an arc of weight 0, are contracted, each path x -> dummy -> y
    becoming an arc x -> y. Dummy nodes are left without arcs."""
    if direction == "from":
        arcs = graph._reach_graph
    else:
        arcs = graph._reach_graph_reversed
    real = graph._real_nodes()
    if real is None:
        return arcs

    coo = arcs.tocoo()
    row, col, weight = coo.row, coo.col, coo.data
    into = ~real[col]
    out = ~real[row]
    regular = ~into & ~out
    via = pd.DataFrame({"x": row[into], "d": col[into], "w1": weight[into]}).merge(
        pd.DataFrame({"d": row[out], "y": col[out], "w2": weight[out]}), on="d"
    )
    via = via.loc[via["x"] != via["y"]]
    rows = np.r_[row[regular], via["x"].to_numpy()]
    cols = np.r_[col[regular], via["y"].to_numpy()]
    data = np.r_[weight[regular], (via["w1"] + via["w2"]).to_numpy()]
    if len(data) == 0:
        return ss.csr_array(arcs.shape)
    # cheapest of parallel arcs
    order = np.lexsort((data, cols, rows))
    rows, cols, data = rows[order], cols[order], data[order]
    first = np.r_[True, (rows[1:] != rows[:-1]) | (cols[1:] != cols[:-1])]
    return ss.csr_array((data[first], (rows[first], cols[first])), shape=arcs.shape)


def precompute_distance(
    arcs: ss.csr_array, distance: float, budget: int, seed: int = 0
) -> float | None:
    """Largest precompute distance, at most distance, whose ranges fit in budget
    bytes, None if even the shortest one does not.

    The number of nodes within a distance of a node is estimated from a sample
    of nodes; pandana stores about PAIR_BYTES bytes per (node, reached node)."""
    n = arcs.shape[0]
    pairs = budget / PAIR_BYTES
    k = min(SAMPLE_SIZE, n)
    sample = np.random.default_rng(seed).choice(n, k, replace=False)
    dist = sc.dijkstra(arcs, directed=True, indices=sample, limit=distance)
    reached = np.sort(dist[np.isfinite(dist)])
    # pairs in the sample allowed by the budget: k * pairs / n
    allowed = int(k * pairs / n)
    if allowed >= len(reached):
        return float(distance)
    if allowed == 0:
        return None
    # below the first distance that would exceed the budget
    limit = float(np.nextafter(reached[allowed], -np.inf))
    return limit if limit > 0 else None


def _pandana_network(graph: PandasGraph, direction: str, precompute: float | None):
    """The cached pandana network of a direction, precomputed at least at
    precompute. pandana adds the ranges of a second precompute to the first
    ones, doubling results: a larger precompute builds a new network"""
    cache = graph.__dict__.setdefault("_pandana_networks", {})
    cached = cache.get(direction)
    if cached is not None:
        net, done = cached
        if precompute is None or (done is not None and done >= precompute):
            return net

    pandana = _import_pandana()
    arcs = _pandana_arcs(graph, direction).tocoo()
    n = arcs.shape[0]
    positive = arcs.data[arcs.data > 0]
    if len(positive) and np.median(positive) < 1:
        warnings.warn(
            "pandana truncates each arc weight to 0.001: with weights below 1, "
            "distances lose precision, use smaller units (seconds, meters)",
            stacklevel=4,
        )
    # coordinates are not used by aggregations: one point per internal node
    x = pd.Series(np.arange(n, dtype=np.float64))
    net = pandana.Network(
        x,
        x * 0,
        pd.Series(arcs.row.astype(np.int64)),
        pd.Series(arcs.col.astype(np.int64)),
        pd.DataFrame({"weight": arcs.data}),
        twoway=False,
    )
    if precompute is not None:
        net.precompute(precompute)
    cache[direction] = (net, precompute)
    return net


def pandana_network(
    graph: PandasGraph,
    direction: str,
    precompute: bool | float | None,
    memory: float | int,
    distance: float,
):
    """The pandana network of a direction, precomputed as asked: None
    estimates the largest distance, at most distance, that fits in memory"""
    _import_pandana()
    if precompute is None:
        budget = memory_budget(memory)
        arcs = _pandana_arcs(graph, direction)
        precompute = precompute_distance(arcs, distance, budget)
    elif precompute is False:
        precompute = None
    elif precompute is True or not (
        isinstance(precompute, (int, float, np.integer, np.floating))
        and np.isfinite(precompute)
        and precompute > 0
    ):
        raise ValueError("precompute must be None, False or a positive number")
    else:
        precompute = float(precompute)
    return _pandana_network(graph, direction, precompute)


def _pandana_aggregate(
    graph: PandasGraph,
    internal: np.ndarray,
    frame: pd.DataFrame,
    distances: np.ndarray,
    agg: str,
    decay: str,
    direction: str,
    precompute: bool | float | None,
    memory: float | int,
) -> np.ndarray:
    """Array of shape (columns, distances, internal nodes)"""
    dmax = float(distances.max())
    net = pandana_network(graph, direction, precompute, memory, dmax)

    n = graph._reach_graph.shape[0]
    data = frame.to_numpy()
    res = np.zeros((data.shape[1], len(distances), n))
    for j in range(data.shape[1]):
        valid = ~np.isnan(data[:, j])
        if not valid.any():
            empty = np.nan if agg in ("mean", "min", "max") else 0.0
            res[j] = empty
            continue
        name = f"_pandasgraph_{j}"
        net.set(pd.Series(internal[valid]), pd.Series(data[valid, j]), name=name)
        for i, radius in enumerate(distances):
            values = net.aggregate(
                float(radius), type=agg, decay=decay, name=name
            ).to_numpy(dtype=np.float64)
            if agg in ("mean", "min", "max"):
                # pandana gives 0 or -1 to nodes without values
                count = net.aggregate(
                    float(radius), type="count", decay="flat", name=name
                ).to_numpy()
                values = np.where(count > 0, values, np.nan)
            res[j, i] = values
    return res


# -------------------------------------------------------------------------------------
# Entry point


def aggregate(
    graph: PandasGraph,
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
    """See PandasGraph.aggregate"""
    _check_choice(agg, AGGS, "agg")
    _check_choice(decay, DECAYS, "decay")
    _check_choice(direction, DIRECTIONS, "direction")
    _check_choice(engine, ENGINES, "engine")
    decay = DECAYS[decay]
    distances = _distances(distance)
    frame = _value_frame(values)
    internal = _value_nodes(graph, frame)

    if engine == "scipy":
        node_values = _NodeValues(internal, frame)
        res = _scipy_aggregate(
            graph, node_values, distances, agg, decay, direction, chunk_size
        )
    else:
        res = _pandana_aggregate(
            graph,
            internal,
            frame,
            distances,
            agg,
            decay,
            direction,
            precompute,
            memory,
        )

    # real nodes ordered by node id
    real = graph._real_nodes()
    keep = np.arange(res.shape[2]) if real is None else np.flatnonzero(real)
    keep = keep[np.argsort(graph._id_rank[keep], kind="stable")]
    ids = graph.to_external(keep)
    res = res[:, :, keep]
    if agg == "count":
        res = np.rint(res).astype(np.int64)

    index = pd.Index(ids, name="node")
    columns = frame.columns
    if isinstance(values, pd.Series) and np.ndim(distance) == 0:
        return pd.Series(res[0, 0], index=index, name=values.name)
    if np.ndim(distance) == 0:
        return pd.DataFrame(res[:, 0, :].T, index=index, columns=columns)
    dist_index = pd.Index(distances, name="distance")
    if isinstance(values, pd.Series):
        return pd.DataFrame(res[0].T, index=index, columns=dist_index)
    flat = res.reshape(-1, res.shape[2]).T
    multi = pd.MultiIndex.from_product([columns, dist_index])
    return pd.DataFrame(flat, index=index, columns=multi)
