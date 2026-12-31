"""Edges that meet each node, to go through a network from edge to edge"""

import numpy as np
import pandas as pd

from pandasgraph._typing import ArrayLike


class NodeEdges:
    """Table of the edges that meet each node.

    Where `PandasGraph` searches for paths and gives nodes, this table gives the
    edges, by their position in `df`, without their direction. It is computed
    once: each question then costs the number of edges in its answer, not the
    size of the network. It does not follow later changes of `df`.

    Parameters
    ----------
    df : pandas.DataFrame
        Edges. Parallel edges and loops are kept.
    source, target : str
        Node id columns, of any type, without missing values.

    Examples
    --------
    >>> streets = pd.DataFrame({"source": [1, 2, 3], "target": [2, 3, 4]})
    >>> table = NodeEdges(streets, "source", "target")
    >>> table.edges([2])
       item  row  reversed  other
    0     0    1     False      3
    1     0    0      True      1
    >>> table.around([1], steps=1).tolist()
    [True, True, False]
    """

    def __init__(self, df: pd.DataFrame, source: str, target: str):
        ids = pd.concat([df[source], df[target]], ignore_index=True)
        if ids.isna().any():
            raise ValueError("source and target must not contain missing values")
        codes, nodes = pd.factorize(ids)
        self._index = df.index
        self._nodes = pd.Index(nodes.to_numpy(), name="node")
        n = len(df)
        self._source, self._target = codes[:n], codes[n:]
        # ends of the edges sorted by node: sources, then targets
        self._ends = np.argsort(codes, kind="stable")
        self._degree = np.bincount(codes, minlength=len(nodes))
        self._first = np.cumsum(self._degree) - self._degree

    def __len__(self) -> int:
        return len(self._nodes)

    def __contains__(self, node) -> bool:
        return node in self._nodes

    def __repr__(self) -> str:
        return f"NodeEdges({len(self._nodes)} nodes, {len(self._index)} edges)"

    @property
    def nodes(self) -> pd.Index:
        """Index "node" of the node ids, in order of first appearance in the
        sources, then in the targets."""
        return self._nodes

    def degree(self) -> pd.Series:
        """Number of edges of each node, a loop counting twice.

        Returns
        -------
        pandas.Series
            Degrees indexed by node id.
        """
        return pd.Series(self._degree.copy(), index=self._nodes)

    def edges(self, nodes: pd.Series | pd.Index | ArrayLike) -> pd.DataFrame:
        """Edges that meet each of the nodes given.

        Parameters
        ----------
        nodes : pandas.Series, pandas.Index or array-like
            Node ids, that may be repeated.

        Returns
        -------
        pandas.DataFrame
            One row per node given and edge, in the order of the nodes: item
            (position in `nodes`), row (position of the edge in `df`), reversed
            (true when the node is the target of the edge) and other (id of the
            node at the other end). The edges that leave a node come before those
            that reach it, each in the order of `df`. A loop has two rows.

        Raises
        ------
        ValueError
            If an id is not a node of the edges.
        """
        at = self._positions(nodes)
        ends = self._ends_of(at)
        row, reversed_ = self._split(ends)
        other = np.where(reversed_, self._source[row], self._target[row])
        return pd.DataFrame(
            {
                "item": np.repeat(np.arange(len(at)), self._degree[at]),
                "row": row,
                "reversed": reversed_,
                "other": self._nodes.take(other),
            }
        )

    def around(
        self,
        nodes: pd.Series | pd.Index | ArrayLike,
        steps: int = 0,
        *,
        through: pd.Series | pd.Index | ArrayLike | None = None,
        ends: str = "any",
    ) -> pd.Series:
        """Mask of the edges around nodes, within a number of edges.

        Parameters
        ----------
        nodes : pandas.Series, pandas.Index or array-like
            Node ids to start from.
        steps : int
            Number of edges to go along from `nodes`: 0 for the edges that meet
            them only.
        through : pandas.Series, pandas.Index or array-like, optional
            Ids of the nodes where the search goes on, for example those of
            degree 2 to stop at the junctions; every node if None. The search
            always leaves from `nodes`.
        ends : {"any", "both"}
            "any" for the edges with at least one end reached, an end where the
            search stops (not in `through`) not counting; "both" for the edges
            with their two ends reached, those where the search stops included.

        Returns
        -------
        pandas.Series
            Booleans with the index of `df`.

        Raises
        ------
        ValueError
            If an id is not a node of the edges.
        """
        if ends not in ("any", "both"):
            raise ValueError(f"ends must be 'any' or 'both', not {ends!r}")
        if steps < 0:
            raise ValueError("steps must not be negative")
        passed = np.full(len(self), through is None)
        if through is not None:
            passed[self._positions(through)] = True
        current = np.unique(self._positions(nodes))
        # the nodes given are always left
        passed[current] = True
        reached = np.zeros(len(self), dtype=bool)
        reached[current] = True
        for _ in range(steps):
            row, reversed_ = self._split(self._ends_of(current))
            other = np.where(reversed_, self._source[row], self._target[row])
            new = np.unique(other[~reached[other]])
            reached[new] = True
            current = new[passed[new]]
            if not len(current):
                break
        if ends == "both":
            mask = reached[self._source] & reached[self._target]
        else:
            left = reached & passed
            mask = left[self._source] | left[self._target]
        return pd.Series(mask, index=self._index)

    def _positions(self, nodes) -> np.ndarray:
        """Positions of node ids in the table"""
        ids = pd.Index(nodes)
        if not len(ids):
            # an empty list gives ids of type object
            return np.zeros(0, dtype=np.int64)
        at = self._nodes.get_indexer(ids.to_numpy())
        if (at < 0).any():
            unknown = ids[at < 0].unique()[:5]
            raise ValueError(f"Nodes not in the edges: {unknown.tolist()}")
        return at

    def _ends_of(self, at: np.ndarray) -> np.ndarray:
        """Ends of the edges that meet the nodes at positions, node by node"""
        count = self._degree[at]
        skipped = self._first[at] - (np.cumsum(count) - count)
        return self._ends[np.repeat(skipped, count) + np.arange(count.sum())]

    def _split(self, ends: np.ndarray) -> tuple[np.ndarray, np.ndarray]:
        """Row of the edge of each end, and true for a target"""
        n = len(self._index)
        reversed_ = ends >= n
        return ends - n * reversed_, reversed_
