"""Chains of edges without branches, to be merged into single edges"""

import numpy as np
import pandas as pd

from pandasgraph._deprecation import deprecated
from pandasgraph.indicators import undirected_degrees
from pandasgraph.pandasgraph import PandasGraph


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

    Arguments:
        df : edges
        source, target : node id columns
        max_length : maximum number of edges of a chain
        dropna : if True, only the edges of chains, otherwise every edge of
            df, an edge out of any chain being its own chain

    Returns:
        DataFrame with the index of df, columns id (chain id), pos (position
        of the edge in its chain) and reversed (true when the edge must be
        reversed to follow its chain)
    """
    return _ChainIds(df, source, target).ids(dropna=dropna, max_length=max_length)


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

        # case 1 : 2 edges mapped to one linear edge
        subset = pairs.loc[
            (pairs[_s_deg] > 2) & (pairs[_t_deg] > 2),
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

        res.append(self._parse_lids(subset, index, mapper, max_length))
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
        res.append(self._parse_lids(subset, index, mapper, max_length))
        res = pd.concat(res)

        # drop duplicated rows and return position, linear id and if reversed
        res = res.reset_index(names="id")
        res["id"] = res["id"].abs()

        res["reversed"] = res["arcid"] < 0
        res["arcid"] = res["arcid"].abs()

        res = res.sort_values(["id", "pos"])
        res = res.drop_duplicates("arcid", keep="first", ignore_index=True)
        res["id"] = pd.factorize(res["id"])[0]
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

    def _parse_lids(self, df, index, mapper, max_iter):
        subset = df.copy()
        pos = 0
        linearid = subset["arcid_0"].to_numpy()
        array = subset["innerid_1"].to_numpy()
        res = [self._pack_lids(linearid, linearid, pos, mapper=None)]

        pos += 1
        res.append(self._pack_lids(array, linearid, pos, mapper))

        while np.count_nonzero(array) > 0 and pos < max_iter:
            pos += 1
            array = np.take(index, array)
            res.append(self._pack_lids(array, linearid, pos, mapper))

        return pd.concat(res)


class MergeIds(_ChainIds):
    """Deprecated: use merge_chains"""

    def __init__(self, data: pd.DataFrame, source: str, target: str):
        deprecated("MergeIds(df, source, target).ids() is replaced by merge_chains")
        super().__init__(data, source, target)
