"""Ways of lowest cost of many separate graphs, all found by one search"""

import numpy as np
import pandas as pd
import scipy.sparse as ss
import scipy.sparse.csgraph as sc


def lowest_cost_ways(links: pd.DataFrame, ends: pd.DataFrame) -> pd.DataFrame:
    """Links of the way of lowest cost from each source to its own target.

    One search goes from all the sources together, so its time depends on the
    number of links and not on the number of ways. In return, each target must be
    nearer to its source than to the others, which is always true when the ways are
    in separate graphs: give its own nodes to each way.

    Parameters
    ----------
    links : pandas.DataFrame
        Directed links, columns source, target and cost. The cost is not
        negative, and a link of infinite cost is closed. The cheapest link is used
        if several go from a node to another.
    ends : pandas.DataFrame
        Ends of the ways, columns source and target.

    Returns
    -------
    pandas.DataFrame
        Columns way, label in the index of ends, and link, label in the index of
        links, one row per link followed, way after way, in the order of the
        travel. A way without row has no link to follow: its target is its source
        or can not be reached.

    Raises
    ------
    ValueError
        If a cost is negative or missing, or if a target is nearer to the source
        of another way.

    Examples
    --------
    >>> import pandas as pd
    >>> from pandasgraph import lowest_cost_ways
    >>> links = pd.DataFrame(
    ...     {
    ...         "source": ["a", "b", "a", "x"],
    ...         "target": ["b", "c", "c", "y"],
    ...         "cost": [1.0, 1.0, 5.0, 2.0],
    ...     },
    ...     index=["ab", "bc", "ac", "xy"],
    ... )
    >>> ends = pd.DataFrame({"source": ["a", "x"], "target": ["c", "y"]})
    >>> lowest_cost_ways(links, ends).values.tolist()
    [[0, 'ab'], [0, 'bc'], [1, 'xy']]
    """
    cost = links["cost"].to_numpy(dtype=float, na_value=np.nan)
    if not (cost >= 0).all():
        raise ValueError("the costs of the links must not be negative or missing")

    nodes = [links["source"], links["target"], ends["source"], ends["target"]]
    numbers, ids = pd.factorize(pd.concat(nodes, ignore_index=True))
    if (numbers < 0).any():
        raise ValueError("the nodes of links and ends must not be missing")
    size = len(ids)
    a, b, sources, targets = np.split(
        numbers.astype(np.int64),
        [len(links), 2 * len(links), 2 * len(links) + len(ends)],
    )

    # one link from a node to another, the cheapest one
    row = np.lexsort((cost, b, a))
    row = row[np.isfinite(cost[row])]
    key = a[row] * size + b[row]
    first = np.r_[True, key[1:] != key[:-1]][: len(key)]
    row, key = row[first], key[first]

    way, link = [np.array([], dtype=np.int64)], [np.array([], dtype=np.int64)]
    if len(row) and len(ends):
        graph = ss.csr_array((cost[row], (a[row], b[row])), shape=(size, size))
        _, before, _ = sc.dijkstra(
            graph, indices=sources, min_only=True, return_predecessors=True
        )
        # scipy gives int32, too small for the keys
        before = before.astype(np.int64)
    else:
        before = np.full(size, -1)

    # from the targets back to the sources, one link of all the ways at a time
    is_source = np.zeros(size, dtype=bool)
    is_source[sources] = True
    going, now = np.arange(len(ends)), targets
    while len(going):
        last = before[now]
        stop = last < 0
        if (is_source[now[stop]] & (now[stop] != sources[going[stop]])).any():
            raise ValueError("a target is nearer to the source of another way")
        going, now, last = going[~stop], now[~stop], last[~stop]
        way.append(going)
        link.append(row[np.searchsorted(key, last * size + now)])
        now = last

    way, link = np.concatenate(way[::-1]), np.concatenate(link[::-1])
    order = np.argsort(way, kind="stable")
    return pd.DataFrame(
        {"way": ends.index[way[order]], "link": links.index[link[order]]}
    )
