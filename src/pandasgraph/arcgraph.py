"""Graph that goes from arc to arc, to find the arcs followed by a sequence"""

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc

from pandasgraph.pandasgraph import PandasGraph

# a maximum cost too short for a move is made longer by this factor
WIDEN = 1.7


def arc_links(source: pd.Series, target: pd.Series) -> pd.DataFrame:
    """Pairs of arcs that follow each other: the second starts where the first
    ends.

    Parameters
    ----------
    source, target : pandas.Series
        Node ids of the start and of the end of each directed arc, indexed by
        arc id. A two-way edge is two arcs.

    Returns
    -------
    pandas.DataFrame
        Arc ids, columns arc and next, one row per pair.

    Examples
    --------
    >>> import pandas as pd
    >>> from pandasgraph import arc_links
    >>> source = pd.Series([1, 2, 2], index=["a", "b", "c"])
    >>> target = pd.Series([2, 3, 4], index=["a", "b", "c"])
    >>> arc_links(source, target).values.tolist()
    [['a', 'b'], ['a', 'c']]
    """
    if not source.index.equals(target.index):
        raise ValueError("source and target must have the same index")
    if not source.index.is_unique:
        raise ValueError("arc ids must be unique")
    return pd.merge(
        pd.DataFrame({"arc": source.index, "node": target.array}),
        pd.DataFrame({"next": source.index, "node": source.array}),
        on="node",
    )[["arc", "next"]]


class ArcGraph:
    """Graph whose nodes are the directed arcs of a network, so that a turn
    from an arc to the next one can have a cost or be forbidden.

    Parameters
    ----------
    costs : pandas.Series
        Cost of each arc, finite and non-negative, indexed by arc id.
    links : pandas.DataFrame
        Arcs that can follow each other, columns arc and next, as given by
        `arc_links`, and an optional column penalty, the cost of the turn, 0 by
        default. Drop the forbidden turns.

    Examples
    --------
    The arcs a and b are the two ways of the same street:

    >>> import pandas as pd
    >>> from pandasgraph import ArcGraph, arc_links
    >>> arcs = pd.DataFrame(
    ...     {"source": [1, 2, 2], "target": [2, 1, 3], "cost": [10.0, 10.0, 5.0]},
    ...     index=["a", "b", "c"],
    ... )
    >>> links = arc_links(arcs["source"], arcs["target"])
    >>> u_turn = links["arc"].isin(["a", "b"]) & links["next"].isin(["a", "b"])
    >>> links["penalty"] = u_turn * 60.0
    >>> ArcGraph(arcs["cost"], links)
    ArcGraph(3 arcs, 3 links)
    """

    def __init__(self, costs: pd.Series, links: pd.DataFrame):
        if not isinstance(costs, pd.Series):
            raise TypeError("costs must be a Series indexed by arc id")
        if not costs.index.is_unique:
            raise ValueError("arc ids must be unique")
        self._costs = costs.to_numpy(dtype=np.float64, na_value=np.nan)
        if not (np.isfinite(self._costs) & (self._costs >= 0)).all():
            raise ValueError("costs must be finite and non-negative")
        self.arcs = costs.index
        first = self.arcs.get_indexer(links["arc"])
        then = self.arcs.get_indexer(links["next"])
        if (first < 0).any() or (then < 0).any():
            raise ValueError("links must join arcs of costs")
        penalty = np.zeros(len(links))
        if "penalty" in links.columns:
            penalty = links["penalty"].to_numpy(dtype=np.float64, na_value=np.nan)
        # the cost to an arc is the cost to its end: turn, then whole arc
        self.graph = PandasGraph(
            pd.Series(first),
            pd.Series(then),
            weights=pd.Series(self._costs[then] + penalty),
            directed=True,
        )
        # no route to an arc is shorter than a link without penalty
        free = penalty == 0
        self._free = np.unique(self._code(first[free], then[free]))
        self._n_links = len(links)

    def __len__(self) -> int:
        return len(self.arcs)

    def __contains__(self, arc) -> bool:
        return arc in self.arcs

    def __repr__(self) -> str:
        return f"ArcGraph({len(self)} arcs, {self._n_links} links)"

    def _code(self, first: np.ndarray, then: np.ndarray) -> np.ndarray:
        """One number for each pair of arcs"""
        return first.astype(np.int64) * len(self.arcs) + then

    # ------------------------------------------------------------------------------
    # matching

    def match(
        self,
        candidates: pd.DataFrame,
        moves: pd.DataFrame,
        *,
        scale: float = 1.0,
        backward: float = 0.0,
        gap_cost: float | None = None,
    ) -> pd.DataFrame:
        """Most likely arc of each step of sequences (the points of a trace, the
        stops of a line), and the route between them.

        The total of the costs of the candidates and of the moves is the lowest
        one. The cost of a move is the cost of its route, from position to
        position, or its difference with the expected one. No geometry is needed:
        the candidates are, for example, the arcs close to each point.

        Parameters
        ----------
        candidates : pandas.DataFrame
            Possible arcs of each step, with a unique index and columns sequence,
            step (0, 1, 2... without a gap in a sequence), arc, position (from 0
            at the start of the arc to 1 at its end) and cost.
        moves : pandas.DataFrame
            Settings of the move to each step but the first, indexed by sequence
            and step, with columns:

            - limit: maximum cost of the route;
            - first_limit, optional: maximum cost of the first search, made longer
              up to limit for the moves that need it only; same result, faster if
              limit is often much too large;
            - expected, optional: expected cost of the route. The cost of the move
              is then the difference between both, in absolute value.
        scale : float, default 1.0
            The cost of a move is divided by it.
        backward : float, default 0.0
            Cost of arc that can be followed backward between two steps on the
            same arc, for positions that are not exact.
        gap_cost : float, optional
            Cost of a move without route within its limit, for the sequence to go
            on after a gap. None by default: a sequence that needs such a move is
            left out.

        Returns
        -------
        pandas.DataFrame
            The candidates kept, one by step, by sequence and step, with columns
            route, the cost of the route from the step before, and path, its arcs
            as a pyarrow list, from the arc of the step before to this one. Both
            are missing at the first step and after a gap.

        Notes
        -----
        A step can not be reached by a route that leaves an arc and comes back to
        the same arc.

        See Also
        --------
        route_parts : Part of each arc followed by the routes.
        """
        # only needed here: pandasgraph can be imported without it
        from statisticshelpers import best_sequences

        if not (np.isfinite(scale) and scale > 0):
            raise ValueError("scale must be finite and positive")
        if not backward >= 0:
            raise ValueError("backward must be non-negative")
        if gap_cost is not None and not (np.isfinite(gap_cost) and gap_cost >= 0):
            raise ValueError("gap_cost must be finite and non-negative")
        states = self._check_candidates(candidates)
        first, then = _successive(states)
        rows, limit, bound, expected = _check_moves(moves, states, then)
        gap = np.inf if gap_cost is None else gap_cost

        arc, position = states["arc"].to_numpy(), states["position"].to_numpy()
        a, b = arc[first], arc[then]
        same = a == b
        # from the end of the first arc to the position on the second one
        rest = (1 - position[first]) * self._costs[a]
        rest -= (1 - position[then]) * self._costs[b]
        route = np.full(len(first), np.inf)
        along = (position[then] - position[first]) * self._costs[a]
        forward = same & (along >= -backward)
        route[forward] = np.abs(along[forward])

        # pairs of arcs: the same one is often in several moves
        other = np.flatnonzero(~same)
        codes, pairs = pd.factorize(self._code(a[other], b[other]))
        heads, tails = np.divmod(pairs, len(self.arcs))
        known = np.where(np.isin(pairs, self._free), self._costs[tails], np.inf)
        possible = np.isin(heads, self.graph.nodes) & np.isin(tails, self.graph.nodes)

        def move_cost(value, lowest=False):
            if expected is None:
                return value / scale
            # a lowest route may still become the expected one
            gone = value - expected[rows]
            return (np.maximum(gone, 0) if lowest else np.abs(gone)) / scale

        # A route not found costs at least the limit of its search: when the best
        # sequences use none of these, they are the best ones. Otherwise only the
        # moves concerned are searched further
        search = np.ones(len(limit), dtype=bool)
        transitions = pd.DataFrame({"source": first, "target": then})
        while True:
            row = rows[other]
            asked = search[row]
            most = np.full(len(pairs), -np.inf)
            np.maximum.at(most, codes[asked], bound[row[asked]])
            at = np.flatnonzero(possible & (most >= 0) & ~np.isfinite(known))
            if len(at):
                known[at] = self._distances(
                    heads[at], tails[at], most[at] + self._costs[tails[at]]
                )
            route[other] = known[codes] + rest[other]
            route[route > limit[rows]] = np.inf
            waiting = np.zeros(len(first), dtype=bool)
            waiting[other] = (
                ~np.isfinite(known[codes]) & possible[codes] & (bound[row] < limit[row])
            )
            cost = np.where(np.isfinite(route), move_cost(route), gap)
            lowest = np.minimum(move_cost(bound[rows], lowest=True), gap)
            transitions["cost"] = np.where(waiting, lowest, cost)
            best = best_sequences(states[["sequence", "step", "cost"]], transitions)
            used = best["transition"].dropna().to_numpy(dtype=np.int64)
            search[:] = False
            search[rows[used[waiting[used]]]] = True
            if not search.any():
                break
            bound = np.where(search, np.minimum(bound * WIDEN, limit), bound)

        kept = best.index.to_numpy()
        result = candidates.iloc[states["row"].to_numpy()[kept]].copy()
        moved = best["transition"].notna().to_numpy()
        value = np.full(len(kept), np.nan)
        value[moved] = route[used]
        found = np.isfinite(value)
        result["route"] = np.where(found, value, np.nan)
        # the codes of the pairs of arcs, for the moves from arc to arc
        code = np.full(len(first), -1)
        code[other] = codes
        taken = used[np.isfinite(route[used])]
        paths = self._paths(a[taken], code[taken], heads, tails, known)
        where = np.cumsum(found) - 1
        result["path"] = pd.arrays.ArrowExtensionArray(
            paths.take(pa.array(where, mask=~found))
        )
        return result

    def _check_candidates(self, candidates: pd.DataFrame) -> pd.DataFrame:
        """States by sequence and step, arcs by position, with the row of each
        candidate"""
        names = ["sequence", "step", "arc", "position", "cost"]
        missing = [name for name in names if name not in candidates.columns]
        if missing:
            raise ValueError(f"candidates needs columns {missing}")
        arc = self.arcs.get_indexer(candidates["arc"])
        if (arc < 0).any():
            raise ValueError("the arcs of candidates must be arcs of the graph")
        position = candidates["position"].to_numpy(dtype=np.float64, na_value=np.nan)
        if not ((position >= 0) & (position <= 1)).all():
            raise ValueError("position must be between 0 and 1")
        states = pd.DataFrame(
            {
                "sequence": candidates["sequence"].array,
                "step": candidates["step"].array,
                "arc": arc,
                "position": position,
                "cost": candidates["cost"].array,
                "row": np.arange(len(candidates)),
            }
        )
        return states.sort_values(
            ["sequence", "step"], kind="stable", ignore_index=True
        )

    def _distances(self, heads, tails, limits) -> np.ndarray:
        """Cost from the end of an arc to the end of another, inf above limits"""
        # close arcs are often close in the order of the ids: shorter searches
        order = np.argsort(heads, kind="stable")
        pairs = pd.MultiIndex.from_arrays([heads[order], tails[order]])
        found = self.graph.shortest_distances(
            pairs, limit=pd.Series(limits[order], index=pairs)
        )["cost"]
        res = np.full(len(heads), np.inf)
        res[order[pairs.get_indexer(found.index)]] = found.to_numpy()
        return res

    def _paths(self, start, code, heads, tails, known) -> pa.Array:
        """Arcs of each move, as a list of arc ids: start alone when its code is
        -1, else the shortest path of the pair of its code"""
        pairs, which = np.unique(code[code >= 0], return_inverse=True)
        index = pd.MultiIndex.from_arrays([heads[pairs], tails[pairs]])
        # their cost is known: it bounds the search
        limit = pd.Series(known[pairs] * (1 + 1e-9) + 1e-9, index=index)
        path = pa.array(self.graph.shortest_paths(index, limit=limit)["path"])
        if isinstance(path, pa.ChunkedArray):
            path = path.combine_chunks()
        # one list per move: its path, or its arc alone
        alone = np.flatnonzero(code < 0)
        single = pa.ListArray.from_arrays(
            pa.array(np.arange(len(alone) + 1), pa.int32()),
            pa.array(start[alone], pa.int64()),
        )
        place = np.empty(len(code), dtype=np.int64)
        place[alone] = np.arange(len(alone))
        place[code >= 0] = len(alone) + which
        lists = pa.concat_arrays([single, path.cast(single.type)])
        lists = lists.take(pa.array(place))
        ids = pa.array(self.arcs).take(lists.flatten())
        return pa.ListArray.from_arrays(
            pa.array(np.r_[0, np.cumsum(pc.list_value_length(lists))], pa.int32()),
            ids,
        )


def _successive(states: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    """Rows of the candidates of each step, each with those of the next step"""
    sequence, _ = pd.factorize(states["sequence"])
    step = states["step"].to_numpy(dtype=np.int64)
    new = np.r_[True, (np.diff(sequence) != 0) | (np.diff(step) != 0)][: len(step)]
    start = np.flatnonzero(new)
    size = np.diff(np.r_[start, len(step)])
    block = np.cumsum(new) - 1
    # the block after, if it is in the same sequence
    after = np.r_[sequence[start[1:]] == sequence[start[:-1]], False][: len(start)]
    count = np.where(after, np.r_[size[1:], 0][: len(size)], 0)[block]
    first = np.repeat(np.arange(len(step)), count)
    rank = np.arange(len(first)) - np.repeat(np.cumsum(count) - count, count)
    then = np.r_[start[1:], 0][: len(start)][block[first]] + rank
    return first, then


def _check_moves(moves: pd.DataFrame, states: pd.DataFrame, then: np.ndarray):
    """Row in moves of each transition, and the limits, first limits and expected
    costs (None if not given) of the moves"""
    if moves.index.nlevels != 2 or not moves.index.is_unique:
        raise ValueError("moves needs a unique index of sequence and step")
    if "limit" not in moves.columns:
        raise ValueError("moves needs a column limit")
    steps = states[["sequence", "step"]].drop_duplicates()
    place = moves.index.get_indexer(pd.MultiIndex.from_frame(steps))
    if (place[steps["step"].to_numpy(dtype=np.int64) > 0] < 0).any():
        raise ValueError("moves needs a row for each step after the first")
    number = np.zeros(len(states), dtype=np.int64)
    number[steps.index] = 1
    rows = place[np.cumsum(number) - 1][then]

    def values(name):
        value = moves[name].to_numpy(dtype=np.float64, na_value=np.nan)
        if not (np.isfinite(value) & (value >= 0)).all():
            raise ValueError(f"{name} of moves must be finite and non-negative")
        return value

    limit = values("limit")
    bound = limit
    if "first_limit" in moves.columns:
        bound = values("first_limit")
        if not (bound > 0).all():
            raise ValueError("first_limit of moves must be positive")
        bound = np.minimum(bound, limit)
    expected = values("expected") if "expected" in moves.columns else None
    return rows, limit, bound, expected


def route_parts(matched: pd.DataFrame) -> pd.DataFrame:
    """Part of each arc followed by the routes of `ArcGraph.match`.

    Parameters
    ----------
    matched : pandas.DataFrame
        Result of `ArcGraph.match`.

    Returns
    -------
    pandas.DataFrame
        One row per arc of each route, in the order of the route, with the
        sequence and step it goes to, arc, and start and end, positions on the arc
        from 0 to 1. A short way back on an arc has an end equal to its start.
    """
    path = pa.array(matched["path"])
    if isinstance(path, pa.ChunkedArray):
        path = path.combine_chunks()
    at = pc.list_parent_indices(path).to_numpy()
    first = np.r_[True, at[1:] != at[:-1]][: len(at)]
    last = np.r_[at[1:] != at[:-1], True][: len(at)]
    position = matched["position"].to_numpy(dtype=np.float64)
    start = np.where(first, position[at - 1], 0.0)
    return pd.DataFrame(
        {
            "sequence": matched["sequence"].array[at],
            "step": matched["step"].array[at],
            "arc": pd.arrays.ArrowExtensionArray(pc.list_flatten(path)),
            "start": start,
            "end": np.maximum(np.where(last, position[at], 1.0), start),
        }
    )
