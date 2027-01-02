"""Chains of edges to merge into single edges, and edges to split into parts"""

import logging

import numpy as np
import pandas as pd
from pandas.api.types import is_integer_dtype

from pandasgraph.indicators import undirected_degrees
from pandasgraph.pandasgraph import PandasGraph

logger = logging.getLogger(__name__)


def merge_chains(
    df: pd.DataFrame,
    source: str,
    target: str,
    *,
    max_length: int = 100,
    dropna: bool = False,
) -> pd.DataFrame:
    """Group the edges forming chains without branches, joined at nodes of
    degree 2, to merge each chain into a single edge.

    Chains start at a branch: an isolated path or cycle without any branch is
    not merged.

    Parameters
    ----------
    df : pandas.DataFrame
        Edges.
    source, target : str
        Node id columns.
    max_length : int
        Maximum number of edges of a chain: a longer one is cut in parts of this
        number of edges, the last one shorter.
    dropna : bool
        If True, only the edges of chains, otherwise every edge of `df`, an
        edge out of any chain being its own chain.

    Returns
    -------
    pandas.DataFrame
        The index of `df`, columns id (chain id), pos (position of the edge
        in its chain) and reversed (true when the edge must be reversed to
        follow its chain).
    """
    return _ChainIds(df, source, target).ids(dropna=dropna, max_length=max_length)


def directed_chains(
    df: pd.DataFrame,
    source: str,
    target: str,
    *,
    keys: list[str] | None = None,
    breaks=None,
) -> pd.DataFrame:
    """Chains of directed edges, through the nodes with exactly one edge in and
    one edge out, in the direction of the edges, vectorized.

    Unlike merge_chains, the direction of the edges is kept (for example one way
    streets oriented in the direction of traffic): a chain continues from an edge
    to the next one when the node between them is the target of the first edge
    only and the source of the second one only, among the edges of `df`.

    Parameters
    ----------
    df : pandas.DataFrame
        Directed edges, from `source` to `target`.
    source, target : str
        Node id columns.
    keys : list of str, optional
        Columns that must be equal for a chain to continue (missing values are
        equal); none if None.
    breaks : array-like of bool, optional
        Edges after which a chain stops, by position (for example a sharp turn
        to the next edge, computed by the caller); none if None.

    Returns
    -------
    pandas.DataFrame
        The index of `df`, columns id (chain id, from 0, in the order of the
        first edge of each chain) and pos (position of the edge along its chain,
        from 0). A cycle of edges without any other edge in or out becomes a
        chain that starts at its first edge in the order of `df`.
    """
    n = len(df)
    src = df[source].to_numpy()
    tgt = df[target].to_numpy()
    nodes, inv = np.unique(np.concatenate([src, tgt]), return_inverse=True)
    s_i, t_i = inv[:n], inv[n:]
    indeg = np.bincount(t_i, minlength=len(nodes))
    outdeg = np.bincount(s_i, minlength=len(nodes))
    out_edge = np.full(len(nodes), -1)
    out_edge[s_i] = np.arange(n)
    through = (indeg[t_i] == 1) & (outdeg[t_i] == 1)
    nxt = np.where(through, out_edge[t_i], -1)
    if keys:
        # a chain continues where every key is equal (missing values too)
        same = np.ones(n, dtype=bool)
        m = nxt >= 0
        for col in keys:
            values = pd.factorize(df[col], use_na_sentinel=False)[0]
            same[m] &= values[nxt[m]] == values[m]
        nxt[~same] = -1
    if breaks is not None:
        breaks = np.asarray(breaks, dtype=bool)
        if breaks.shape != (n,):
            raise ValueError("breaks must have the length of df")
        nxt[breaks] = -1
    nxt[nxt == np.arange(n)] = -1

    chain = np.full(n, -1)
    pos = np.full(n, -1)
    has_prev = np.zeros(n, dtype=bool)
    has_prev[nxt[nxt >= 0]] = True
    heads = np.flatnonzero(~has_prev)
    next_id = 0
    while True:
        cur = heads
        ids = next_id + np.arange(len(cur))
        next_id += len(cur)
        k = 0
        while len(cur):
            chain[cur], pos[cur] = ids, k
            step = nxt[cur]
            keep = step >= 0
            keep[keep] &= chain[step[keep]] < 0
            cur, ids, k = step[keep], ids[keep], k + 1
        left = np.flatnonzero(chain < 0)
        if not len(left):
            break
        # cycles: each one starts at its first edge in the order of df
        heads = _cycle_starts(left, nxt)
    # chain ids in the order of the first edge of each chain (its edge at
    # position 0)
    head = pd.Series(np.flatnonzero(pos == 0), index=chain[pos == 0])
    rank = pd.Series(np.arange(len(head)), index=head.sort_values().index)
    return pd.DataFrame(
        {"id": rank.reindex(chain).to_numpy(), "pos": pos},
        index=df.index,
    )


def _cycle_starts(left: np.ndarray, nxt: np.ndarray) -> np.ndarray:
    """The first edge (smallest position) of each cycle of the edges left"""
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    n = len(nxt)
    m = nxt[left] >= 0
    graph = coo_matrix((np.ones(int(m.sum())), (left[m], nxt[left][m])), shape=(n, n))
    _, label = connected_components(graph, directed=True, connection="weak")
    groups = pd.Series(left).groupby(label[left]).min()
    return groups.to_numpy()


def node_groups(first, second) -> pd.Series:
    """Groups of nodes joined by pairs, vectorized.

    Parameters
    ----------
    first, second : array-like
        The two nodes of each pair, of the same length.

    Returns
    -------
    pandas.Series
        The representative of the group of each node of the pairs (its
        smallest node id), indexed by node id, sorted.
    """
    from scipy.sparse import coo_matrix
    from scipy.sparse.csgraph import connected_components

    first, second = np.asarray(first), np.asarray(second)
    if first.shape != second.shape:
        raise ValueError("first and second must have the same length")
    nodes, inv = np.unique(np.concatenate([first, second]), return_inverse=True)
    n = len(nodes)
    k = len(first)
    graph = coo_matrix((np.ones(k), (inv[:k], inv[k:])), shape=(n, n))
    _, label = connected_components(graph, directed=False)
    representative = pd.Series(nodes).groupby(label).transform("min").to_numpy()
    return pd.Series(representative, index=nodes)


def split_edges(
    df: pd.DataFrame,
    source: str,
    target: str,
    length: str,
    cuts: pd.DataFrame,
    *,
    dropna: bool = False,
) -> pd.DataFrame:
    """Parts of the edges cut at positions along them, with a new node at each
    cut, vectorized.

    Parameters
    ----------
    df : pandas.DataFrame
        Edges.
    source, target : str
        Node id columns.
    length : str
        Column of the lengths of the edges, in the unit of the positions.
    cuts : pandas.DataFrame
        One row per cut, in any order: ``row`` (position of the edge in `df`),
        ``position`` (distance from the source of the edge, between 0 and its
        length, both excluded) and ``node`` (id of the node of the cut). Without
        a node column, the nodes are numbered after the largest id of `df`, by
        edge then position; the ids must be integers.
    dropna : bool
        If True, only the parts of the edges that are cut, otherwise every edge
        of `df`, an edge without any cut being a single part.

    Returns
    -------
    pandas.DataFrame
        One row per part, by edge in the order of `df` then along it, with the
        index label of its edge. Columns row (position of the edge in `df`), pos
        (position of the part in its edge, from 0), start and end (distances from
        the source of the edge), the source and target columns of `df`, first and
        last (true when the part keeps the source, or the target, of the edge).

    Examples
    --------
    >>> streets = pd.DataFrame({"source": [1], "target": [2], "length": [100.0]})
    >>> cuts = pd.DataFrame({"row": [0], "position": [40.0], "node": [12]})
    >>> parts = split_edges(streets, "source", "target", "length", cuts)
    >>> parts[["source", "target", "start", "end"]]
       source  target  start    end
    0       1      12    0.0   40.0
    0      12       2   40.0  100.0
    """
    own = ["row", "pos", "start", "end", "first", "last"]
    if source in own or target in own:
        raise ValueError(f"source and target must not be one of {own}")
    missing = {"row", "position"} - set(cuts.columns)
    if missing:
        raise ValueError(f"cuts must have the columns {sorted(missing)}")
    if cuts[["row", "position"]].isna().any(axis=None):
        raise ValueError("cuts must not contain missing values")
    row = cuts["row"].to_numpy("int64")
    position = cuts["position"].to_numpy("float64")
    if ((row < 0) | (row >= len(df))).any():
        raise ValueError("the rows of cuts must be positions in df")
    order = np.lexsort((position, row))
    row, position = row[order], position[order]
    size = df[length].to_numpy("float64", na_value=np.nan)
    if not ((position > 0) & (position < size[row])).all():
        raise ValueError("cuts must be between the ends of their edge")
    if ((np.diff(row) == 0) & (np.diff(position) == 0)).any():
        raise ValueError("an edge must not be cut twice at the same position")

    cut = np.bincount(row, minlength=len(df))
    edges = np.flatnonzero(cut) if dropna else np.arange(len(df))
    count = cut[edges] + 1
    part = np.repeat(edges, count)
    pos = np.arange(len(part)) - np.repeat(np.cumsum(count) - count, count)
    first, last = pos == 0, pos == np.repeat(count - 1, count)
    start, end = np.zeros(len(part)), size[part]
    start[~first], end[~last] = position, position

    sources = df[source].iloc[part].reset_index(drop=True)
    targets = df[target].iloc[part].reset_index(drop=True)
    if len(row):
        nodes = _cut_nodes(df, source, target, cuts, order)
        sources[~first] = _like_ids(nodes, sources)
        targets[~last] = _like_ids(nodes, targets)
    res = pd.DataFrame(
        {
            "row": part,
            "pos": pos,
            "start": start,
            "end": end,
            source: sources,
            target: targets,
            "first": first,
            "last": last,
        }
    )
    return res.set_axis(df.index[part])


def _cut_nodes(df, source, target, cuts, order) -> pd.Series:
    """Node of each cut in the order given, new ones without a node column"""
    if "node" in cuts:
        nodes = cuts["node"].iloc[order]
        if nodes.isna().any():
            raise ValueError("cuts must not contain missing values")
        return nodes
    if not (is_integer_dtype(df[source]) and is_integer_dtype(df[target])):
        raise ValueError("cuts must have a node column when ids are not integers")
    first = int(max(df[source].max(), df[target].max())) + 1
    return pd.Series(np.arange(first, first + len(order)))


def _like_ids(nodes: pd.Series, ids: pd.Series):
    """Values of nodes with the type of ids"""
    try:
        res = nodes.astype(ids.dtype)
        same = bool((res == nodes).all())
    except (TypeError, ValueError, OverflowError):
        same = False
    if not same:
        raise ValueError("the nodes of cuts must have the type of the ids of df")
    return res.array


class _ChainIds:
    """Extract unique ids and position for arcs to merge in a graph dataframe"""

    def __init__(self, data: pd.DataFrame, source: str, target: str):
        self.data = data
        self.source = source
        self.target = target

    def ids(self, dropna: bool = False, max_length: int = 100):
        """
        Find ids shared by continuous edges, add a position (order), and if
        edges shall be flipped to be merged

        Args:
            dropna : if False, reindex like self.data, otherwise drop NA values
            max_length : max possible number of arcs to be merged

        Returns:
            a Dataframe for each edges with a linearid, position, to_reverse columns"""

        if max_length <= 1:
            raise ValueError("max_length must be greater than 1")

        # column name aliases
        _s = self.source
        _t = self.target
        _s_deg = _s + "_degree"
        _t_deg = _t + "_degree"

        edges = self.data[[_s, _t]].copy()
        edges[[_s_deg, _t_deg]] = self.undirected_degrees()
        # internal arc ids are positions + 1: the sign of an arc id tells its
        # direction, which needs ids other than 0
        edges.index = np.arange(1, len(edges) + 1)
        edges = edges.loc[(edges[_s_deg] == 2) | (edges[_t_deg] == 2)]

        pairs, mapper, index = self._index_lids(edges, "_degree", "arcid", "innerid")

        # case 1 : 2 edges mapped to one linear edge, from a branch to another
        # branch or to a dead end. A pair from a dead end to a branch is the same
        # chain the other way: only the pair starting at the branch is kept
        subset = pairs.loc[
            (pairs[_s_deg] > 2) & ((pairs[_t_deg] > 2) | (pairs[_t_deg] == 1)),
            ["arcid_0", "arcid_1"],
        ]

        res = [
            self._pack_lids(
                subset["arcid_0"].to_numpy(),
                subset["arcid_0"].to_numpy(),
                0,
                None,
            )
        ]
        res.append(
            self._pack_lids(
                subset["arcid_1"].to_numpy(),
                subset["arcid_0"].to_numpy(),
                1,
                None,
            )
        )

        pairs = pairs.loc[(pairs[_s_deg] == 2) | (pairs[_t_deg] == 2)]
        subset = pairs.loc[(pairs[_s_deg] > 2) & (pairs["arcid_0"] > 0)]

        res.append(self._parse_lids(subset, index, mapper))
        res = pd.concat(res)

        # case 2 : iterate on backward if forward not traversed
        # iterate results until all successors are 0

        # drop traversed arcids from pairs
        pairs = pairs.loc[
            (~pairs.arcid_0.isin(res["arcid"].values))
            & (~pairs.arcid_0.isin(res["arcid"].mul(-1).values))
        ]

        res = [res.copy()]
        subset = pairs.loc[(pairs[_s_deg] > 2) & (pairs["arcid_0"] < 0)]
        res.append(self._parse_lids(subset, index, mapper))
        res = pd.concat(res)

        # drop duplicated rows and return position, linear id and if reversed
        res = res.reset_index(names="id")
        res["id"] = res["id"].abs()

        res["reversed"] = res["arcid"] < 0
        res["arcid"] = res["arcid"].abs()

        res = res.sort_values(["id", "pos"])
        res = res.drop_duplicates("arcid", keep="first", ignore_index=True)
        res["id"] = pd.factorize(res["id"])[0]
        chains, longest = (
            res["id"].nunique(),
            int(res["pos"].max() + 1 if len(res) else 0),
        )
        # a chain longer than max_length is cut in parts
        part = res["pos"] // max_length
        cut = int((part[res["pos"] % max_length == 0] > 0).sum())
        if cut:
            res["id"] = res.groupby(["id", part], sort=False).ngroup()
            res["pos"] %= max_length
        logger.info(
            "merge_chains: %d edges of %d in %d chains, the longest has %d edges, "
            "%d cuts at %d edges",
            len(res),
            len(self.data),
            chains,
            longest,
            cut,
            max_length,
        )
        res["id"] = res["id"].astype("int64[pyarrow]")
        res["pos"] = res["pos"].astype("int32[pyarrow]")

        # back from internal arc ids to the index of self.data
        res = res.set_index("arcid")
        if dropna:
            res.index = self.data.index[res.index.to_numpy(dtype="int64") - 1]
            return res

        res = res.reindex(index=np.arange(1, len(self.data) + 1))
        res.index = self.data.index

        # fill default values
        _no_dup = res["id"].isna().copy()
        _max = 0 if _no_dup.all() else int(res["id"].max()) + 1
        res.loc[_no_dup, "id"] = range(_max, _max + _no_dup.sum())
        res.loc[_no_dup, "pos"] = 0
        res.loc[_no_dup, "reversed"] = False

        return res

    def source_target(self) -> tuple[pd.Series, pd.Series]:
        """Return a tuple of source and target columns from self"""
        return self.data[self.source], self.data[self.target]

    def graph(self) -> PandasGraph:
        """Create an undirected graph from the source and target columns"""

        _s, _t = self.source_target()
        return PandasGraph(_s, _t)

    def undirected_degrees(self, suffix: str = "_degree") -> pd.DataFrame:
        """Return a DataFrame with the same index as self.data, and 2 columns
        with the degrees of the source and target nodes"""
        return undirected_degrees(
            self.data, self.source, self.target, graph=self.graph(), suffix=suffix
        )

    def _index_lids(self, edges, degree, arcid, innerid):

        _s, _t = self.source, self.target
        _s_deg, _t_deg = self.source + degree, self.target + degree

        # make edges bidirectional, create an internal id starting at 1

        fwd = (
            edges[[_s, _t, _s_deg, _t_deg]]
            .reset_index(names=arcid)
            .reset_index(names=innerid)
        )
        fwd[innerid] = fwd[innerid] + 1

        switch_cols = {
            _s: _t,
            _t: _s,
            _s_deg: _t_deg,
            _t_deg: _s_deg,
        }
        rev = fwd.rename(columns=switch_cols).copy()
        rev[innerid] = rev[innerid] + fwd[innerid].max()
        rev[arcid] = rev[arcid] * -1

        df = pd.concat([fwd, rev], ignore_index=True)

        mapper = (
            df[[arcid, innerid]]
            .set_index(innerid)
            .sort_index()[arcid]
            .astype("int64[pyarrow]")
        )
        # internal id 0 maps to no arc; concat keeps int64[pyarrow], even
        # when mapper is empty (setting NA by label would infer null[pyarrow])
        missing = pd.Series(
            [pd.NA],
            index=pd.Index([0], name=mapper.index.name),
            name=mapper.name,
            dtype=mapper.dtype,
        )
        mapper = pd.concat([missing, mapper]).sort_index()

        cols = [arcid, innerid]
        pairs = pd.merge(
            df.loc[df[_t_deg] == 2, cols + [_t, _s_deg]],
            df[cols + [_s, _t_deg]],
            left_on=_t,
            right_on=_s,
            how="left",
            suffixes=("_0", "_1"),
        )

        arcid_0, arcid_1 = arcid + "_0", arcid + "_1"
        innerid_0, innerid_1 = innerid + "_0", innerid + "_1"

        # drop self pairs
        cols = [innerid_0, innerid_1, _s_deg, _t_deg, arcid_0, arcid_1]
        pairs = pairs.loc[pairs[arcid_0].abs() != pairs[arcid_1].abs(), cols]

        # index : numpy array of successors at position, if no successor point to 0
        index = pairs[[innerid_0, innerid_1]].set_index(innerid_0)
        index = index[innerid_1].reindex_like(mapper)
        index = index.fillna(0).astype("int64[pyarrow]")
        index.loc[0] = 0
        index = index.sort_index()

        return pairs, mapper, index.to_numpy()

    def _pack_lids(self, values, index, pos, mapper=None):
        if mapper is None:
            _vals = values
        else:
            _vals = mapper.loc[values].values
        df = pd.Series(data=_vals, index=index).to_frame("arcid")
        df["pos"] = pos
        return df.loc[values != 0].copy()

    def _parse_lids(self, df, index, mapper):
        subset = df.copy()
        pos = 0
        linearid = subset["arcid_0"].to_numpy()
        array = subset["innerid_1"].to_numpy()
        res = [self._pack_lids(linearid, linearid, pos, mapper=None)]

        pos += 1
        res.append(self._pack_lids(array, linearid, pos, mapper))

        # a chain starts at a branch, so it has an end; the ended ones are left
        while len(array) > 0:
            pos += 1
            array = np.take(index, array)
            linearid, array = linearid[array != 0], array[array != 0]
            res.append(self._pack_lids(array, linearid, pos, mapper))

        return pd.concat(res)
