"""Edge indicators from a DataFrame of edges: components, degrees, dead ends.

Every function takes the edges, the source and target column names, and an
optional graph already built from them; without it, an undirected graph is
built from the source and target columns."""

import logging

import pandas as pd

from pandasgraph.pandasgraph import PandasGraph

logger = logging.getLogger(__name__)


def _graph(
    df: pd.DataFrame, source: str, target: str | None, graph: PandasGraph | None
) -> PandasGraph:
    """graph, or an undirected graph of the source and target columns"""
    if graph is not None:
        return graph
    if target is None:
        raise ValueError("target is needed to build the graph, or give graph")
    return PandasGraph(df[source], df[target])


def components(
    df: pd.DataFrame,
    source: str,
    target: str | None = None,
    *,
    graph: PandasGraph | None = None,
    connection: str = "weak",
) -> pd.Series:
    """Connected component id of each edge.

    Parameters
    ----------
    df : pandas.DataFrame
        Edges.
    source, target : str
        Node id columns; `target` is only needed without `graph`.
    graph : PandasGraph, optional
        Graph of the edges, built from `source` and `target` if None.
    connection : {"weak", "strong"}, default "weak"
        Weakly connected components (a directed graph read as undirected), or
        strongly connected components of a directed graph. With strong
        components, the component of an edge is the one of its source: an edge
        between two components gets the component of its source.

    Returns
    -------
    pandas.Series
        The component id of each edge, with the index of `df`.
    """
    graph = _graph(df, source, target, graph)
    df_comp = graph.components(connection)
    res = pd.merge(
        df[[source]],
        df_comp.to_frame("_comp"),
        left_on=source,
        right_index=True,
        how="left",
    )
    return res["_comp"]


def filter_components(
    df: pd.DataFrame,
    source: str,
    target: str,
    *,
    graph: PandasGraph | None = None,
    min_size: int | None = None,
) -> pd.DataFrame:
    """Keep the edges of the components with at least min_size nodes.

    Parameters
    ----------
    df : pandas.DataFrame
        Edges.
    source, target : str
        Node id columns.
    graph : PandasGraph, optional
        Graph of the edges, built from `source` and `target` if None.
    min_size : int, optional
        Minimum number of nodes of a component; None (default) keeps the
        largest component only.

    Returns
    -------
    pandas.DataFrame
        The rows of `df` kept.
    """
    graph = _graph(df, source, target, graph)
    nodes = graph.components()
    counts = nodes.value_counts()

    if min_size is None:
        # component ids follow node order: the largest is not always 0
        kept = nodes.index[nodes.to_numpy() == counts.idxmax()]
    else:
        valid = counts.index[counts.to_numpy() >= min_size]
        kept = nodes.index[nodes.isin(valid).to_numpy()]
    res = df.loc[df[source].isin(kept)]
    logger.info(
        "filter_components: %d edges of %d dropped, %d nodes of %d, "
        "%d components of %d",
        len(df) - len(res),
        len(df),
        len(nodes) - len(kept),
        len(nodes),
        len(counts) - nodes.loc[kept].nunique(),
        len(counts),
    )
    return res


def undirected_degrees(
    df: pd.DataFrame,
    source: str,
    target: str,
    *,
    graph: PandasGraph | None = None,
    suffix: str = "_degrees",
) -> pd.DataFrame:
    """Degrees of the source and target nodes of each edge.

    Parameters
    ----------
    df : pandas.DataFrame
        Edges.
    source, target : str
        Node id columns.
    graph : PandasGraph, optional
        Graph of the edges, built from `source` and `target` if None.
    suffix : str
        Added to the source and target column names to name the result
        columns.

    Returns
    -------
    pandas.DataFrame
        The index of `df`, and 2 columns of degrees.
    """
    deg = _graph(df, source, target, graph).degree()

    res = pd.merge(
        df[[source, target]],
        deg.to_frame(source + suffix),
        left_on=source,
        right_index=True,
    )
    res = pd.merge(
        res,
        deg.to_frame(target + suffix),
        left_on=target,
        right_index=True,
    )
    return res[[source + suffix, target + suffix]]


def is_deadend(
    df: pd.DataFrame,
    source: str,
    target: str,
    *,
    graph: PandasGraph | None = None,
) -> pd.Series:
    """Boolean mask of the edges touching a node of degree 1.

    Parameters
    ----------
    df : pandas.DataFrame
        Edges.
    source, target : str
        Node id columns.
    graph : PandasGraph, optional
        Graph of the edges, built from `source` and `target` if None.

    Returns
    -------
    pandas.Series
        Booleans with the index of `df`.

    Raises
    ------
    TypeError
        If `df` is not a DataFrame.
    """
    if not isinstance(df, pd.DataFrame):
        raise TypeError(
            "is_deadend takes a DataFrame of edges and the names of its source "
            "and target columns"
        )
    deg = _graph(df, source, target, graph).degree()
    ends = deg.index[deg.to_numpy() == 1]
    return df[source].isin(ends) | df[target].isin(ends)
