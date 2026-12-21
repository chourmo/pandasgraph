"""The k nearest starts of every node: nearest equipments, stops...

Two engines give the same results, up to rounding and ties:
    - scipy (default): for k = 1 a single Dijkstra per group, which also gives
      the nearest start; for k > 1 one Dijkstra per start
    - pandana (optional, AGPL-3.0): nearest_pois, multithreaded, without start
      costs
"""

from __future__ import annotations

from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import scipy.sparse as ss
import scipy.sparse.csgraph as sc

from pandasgraph.aggregate import pandana_network

if TYPE_CHECKING:
    from pandasgraph.pandasgraph import PandasGraph

ENGINES = ("scipy", "pandana")


class _Starts:
    """Starts after removing duplicates, ordered by group code then node:
    group codes, internal nodes, costs and external node ids"""

    def __init__(self, graph: PandasGraph, starts: pd.Series, limit: float):
        codes, labels, nodes, costs, names = graph._start_costs(starts)
        self.labels = labels
        self.names = names
        if len(nodes) == 0:
            codes = internal = np.zeros(0, np.int64)
            costs = np.zeros(0)
        else:
            internal = graph.to_internal(nodes)
            codes, internal, costs = graph._lowest_per_node(codes, internal, costs)
        keep = costs <= limit
        self.codes = codes[keep].astype(np.int64)
        self.internal = internal[keep].astype(np.int64)
        self.costs = costs[keep].astype(np.float64)
        self.ids = graph.to_external(self.internal)
        # sorting by rank is sorting by start id, without comparing ids
        self.id_rank = graph._id_rank[self.internal]

    def __len__(self) -> int:
        return len(self.codes)

    def groups(self):
        """Code and slice of each group, starts being ordered by code"""
        if len(self) == 0:
            return
        bounds = np.flatnonzero(np.r_[True, self.codes[1:] != self.codes[:-1]])
        ends = np.r_[bounds[1:], len(self)]
        for first, end in zip(bounds, ends, strict=True):
            yield int(self.codes[first]), slice(first, end)


def _keep_k(code, node, start, cost, ids, k, n):
    """The k lowest costs of each (code, node), ties broken by start id.

    start are rows in the starts, ids the rank of their node ids"""
    key = code * n + node
    order = np.lexsort((ids[start], cost, key))
    key, code, node, start, cost = (
        key[order],
        code[order],
        node[order],
        start[order],
        cost[order],
    )
    first = np.r_[True, key[1:] != key[:-1]]
    group_start = np.maximum.accumulate(np.where(first, np.arange(len(key)), 0))
    rank = np.arange(len(key)) - group_start
    keep = rank < k
    return code[keep], node[keep], start[keep], cost[keep], rank[keep]


def _scipy_nearest(graph, search, starts, k, limit):
    """For k = 1, one Dijkstra per group from virtual nodes, one per start
    linked to its node at its cost: min_only gives the nearest of them"""
    n = search.shape[0]
    m = len(starts)
    augmented = ss.csr_array(
        (
            np.r_[search.data, starts.costs],
            np.r_[search.indices, starts.internal],
            np.r_[search.indptr, search.indptr[-1] + np.arange(1, m + 1)],
        ),
        shape=(n + m, n + m),
    )
    codes, nodes, rows, costs = [], [], [], []
    for code, rows_slice in starts.groups():
        dist, _, sources = sc.dijkstra(
            augmented,
            directed=True,
            indices=n + np.arange(m)[rows_slice],
            limit=limit,
            min_only=True,
            return_predecessors=True,
        )
        reached = np.flatnonzero(np.isfinite(dist[:n]))
        codes.append(np.full(len(reached), code, dtype=np.int64))
        nodes.append(reached)
        rows.append(sources[reached].astype(np.int64) - n)
        costs.append(dist[reached])
    return codes, nodes, rows, costs


def _scipy_k(graph, search, starts, k, limit, chunk_size):
    """For k > 1, one Dijkstra per start, by chunks within each group.

    The k best costs and starts of the group are kept in dense (k, n) arrays.
    For each chunk, the columns of the reached nodes are merged with them:
    each node sorts only its k best and the chunk costs, by cost then start
    id."""
    n = search.shape[0]
    # a source row is dense (8 bytes per node), then reached pairs need about
    # 24 bytes each
    size = graph._chunk_size(chunk_size, 32)
    # ties are broken by start id, a start row of -1 (none) comes last
    id_rank = np.empty(len(starts) + 1, dtype=np.int64)
    id_rank[np.argsort(starts.id_rank, kind="stable")] = np.arange(len(starts))
    id_rank[-1] = len(starts)
    codes, nodes, rows_out, costs = [], [], [], []
    for code, group in starts.groups():
        best_cost = np.full((k, n), np.inf)
        best_row = np.full((k, n), -1, dtype=np.int64)
        for first in range(group.start, group.stop, size):
            rows = np.arange(first, min(first + size, group.stop))
            dist = np.atleast_2d(
                sc.dijkstra(
                    search, directed=True, indices=starts.internal[rows], limit=limit
                )
            )
            dist += starts.costs[rows][:, None]
            dist[dist > limit] = np.inf
            touched = np.flatnonzero(np.isfinite(dist).any(axis=0))
            if len(touched) == 0:
                continue

            # one row per reached node: its k best, then the chunk costs
            cost = np.hstack([best_cost[:, touched].T, dist[:, touched].T])
            del dist
            row = np.hstack(
                [
                    best_row[:, touched].T,
                    np.broadcast_to(rows, (len(touched), len(rows))),
                ]
            )
            order = np.lexsort((id_rank[row], cost), axis=-1)[:, :k]
            cost = np.take_along_axis(cost, order, axis=1).T
            row = np.take_along_axis(row, order, axis=1).T
            row[~np.isfinite(cost)] = -1
            best_cost[:, touched] = cost
            best_row[:, touched] = row

        for rank in range(k):
            reached = np.flatnonzero(best_row[rank] >= 0)
            codes.append(np.full(len(reached), code, dtype=np.int64))
            nodes.append(reached)
            rows_out.append(best_row[rank, reached])
            costs.append(best_cost[rank, reached])
    return codes, nodes, rows_out, costs


def _pandana_k(graph, starts, k, limit, direction, precompute, memory):
    """pandana nearest_pois, one POI category per group"""
    if not np.isfinite(limit):
        raise ValueError("engine='pandana' needs a finite limit")
    if (starts.costs != 0).any():
        raise ValueError("engine='pandana' does not support start costs")
    # pandana gives distances from each node to the POIs
    # the same direction as aggregate: "from" gives the costs from each node
    net = pandana_network(graph, direction, precompute, memory, limit)
    codes, nodes, rows, costs = [], [], [], []
    for code, rows_slice in starts.groups():
        group_rows = np.arange(len(starts))[rows_slice]
        x = pd.Series(starts.internal[group_rows].astype(np.float64))
        net.set_pois(
            category="_pandasgraph",
            maxdist=limit,
            maxitems=k,
            x_col=x,
            y_col=x * 0,
        )
        res = net.nearest_pois(limit, "_pandasgraph", num_pois=k, include_poi_ids=True)
        node_ids = res.index.to_numpy()
        for rank in range(1, k + 1):
            poi = res[f"poi{rank}"].to_numpy()
            found = ~np.isnan(poi)
            codes.append(np.full(found.sum(), code, dtype=np.int64))
            nodes.append(node_ids[found].astype(np.int64))
            rows.append(group_rows[poi[found].astype(np.int64)])
            costs.append(res[rank].to_numpy(dtype=np.float64)[found])
    return codes, nodes, rows, costs


def reach_k(
    graph: PandasGraph,
    starts: pd.Series,
    k: int = 1,
    limit: float | None = None,
    direction: str = "to",
    engine: str = "scipy",
    precompute: bool | float | None = None,
    memory: float | int = 0.1,
    chunk_size: int | None = None,
) -> pd.DataFrame:
    """See PandasGraph.reach_k"""
    if isinstance(k, bool) or not isinstance(k, (int, np.integer)) or k < 1:
        raise ValueError("k must be a positive integer")
    if engine not in ENGINES:
        raise ValueError(f"engine must be one of {list(ENGINES)}, not {engine!r}")
    limit = graph._limit(limit)
    starts = _Starts(graph, starts, limit)
    search = graph._search_graph(direction)
    n = search.shape[0]

    if len(starts) == 0:
        codes, nodes, rows, costs = [], [], [], []
    elif engine == "pandana":
        codes, nodes, rows, costs = _pandana_k(
            graph, starts, k, limit, direction, precompute, memory
        )
    elif k == 1:
        codes, nodes, rows, costs = _scipy_nearest(graph, search, starts, k, limit)
    else:
        codes, nodes, rows, costs = _scipy_k(
            graph, search, starts, k, limit, chunk_size
        )

    empty_i = np.zeros(0, np.int64)
    code = np.concatenate(codes) if codes else empty_i
    node = np.concatenate(nodes) if nodes else empty_i
    row = np.concatenate(rows) if rows else empty_i
    cost = np.concatenate(costs) if costs else np.zeros(0)

    # drop multigraph dummy nodes, rank by cost then start id
    real = graph._real_nodes()
    if real is not None:
        keep = real[node]
        code, node, row, cost = code[keep], node[keep], row[keep], cost[keep]
    code, node, row, cost, rank = _keep_k(code, node, row, cost, starts.id_rank, k, n)

    order = np.lexsort((rank, graph._id_rank[node], code))
    code, node, row, cost, rank = (
        code[order],
        node[order],
        row[order],
        cost[order],
        rank[order],
    )
    node_ids = graph.to_external(node)
    node_name = starts.names[-1]
    arrays = [node_ids, rank + 1]
    names = [node_name, "rank"]
    if starts.labels is not None:
        arrays.insert(0, starts.labels.take(code))
        names.insert(0, starts.names[0])
    index = pd.MultiIndex.from_arrays(arrays, names=names)
    start_ids = starts.ids[row] if len(row) else empty_i
    return pd.DataFrame({"start": start_ids, "cost": cost}, index=index)
