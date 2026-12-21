"""Edge indicators from a DataFrame of edges: components, degrees, dead ends.

Every function takes the edges, the source and target column names, and an
optional graph already built from them; without it, an undirected graph is
built from the source and target columns."""

import pandas as pd

from pandasgraph._deprecation import deprecated, keyword_only
from pandasgraph.pandasgraph import PandasGraph


def _graph(
    df: pd.DataFrame, source: str, target: str | None, graph: PandasGraph | None
) -> PandasGraph:
    """graph, or an undirected graph of the source and target columns"""
    if graph is not None:
        return graph
    if target is None:
        raise ValueError("target is needed to build the graph, or give graph")
    return PandasGraph(df[source], df[target])


@keyword_only(3, "graph")
def components(
    df: pd.DataFrame,
    source: str,
    target: str | None = None,
    *,
    graph: PandasGraph | None = None,
) -> pd.Series:
    """Weakly connected component id of each edge.

    Arguments:
        df : edges
        source, target : node id columns; target is only needed without graph
        graph : graph of the edges, built from source and target if None

    Returns:
        Series aligned on df with the component id of each edge"""
    graph = _graph(df, source, target, graph)
    # weakly connected components: a directed graph is read as undirected
    df_comp = graph.components()
    res = pd.merge(
        df[[source]],
        df_comp.to_frame("_comp"),
        left_on=source,
        right_index=True,
        how="left",
    )
    return res["_comp"]


@keyword_only(3, "graph", "comp_size")
def filter_components(
    df: pd.DataFrame,
    source: str,
    target: str,
    *,
    graph: PandasGraph | None = None,
    min_size: int | None = None,
    comp_size: int | None = None,
) -> pd.DataFrame:
    """Keep the edges of the components with at least min_size nodes.

    Arguments:
        df : edges
        source, target : node id columns
        graph : graph of the edges, built from source and target if None
        min_size : minimum number of nodes of a component; None (default)
            keeps the largest component only
        comp_size : deprecated, comp_size=0 is min_size=None
    """
    if comp_size is not None:
        deprecated("filter_components: comp_size is replaced by min_size")
        min_size = None if comp_size == 0 else comp_size
    graph = _graph(df, source, target, graph)
    nodes = graph.components()
    counts = nodes.value_counts()

    if min_size is None:
        # component ids follow node order: the largest is not always 0
        kept = nodes.index[nodes.to_numpy() == counts.idxmax()]
    else:
        valid = counts.index[counts.to_numpy() >= min_size]
        kept = nodes.index[nodes.isin(valid).to_numpy()]
    return df.loc[df[source].isin(kept)]


@keyword_only(3, "graph", "suffix")
def undirected_degrees(
    df: pd.DataFrame,
    source: str,
    target: str,
    *,
    graph: PandasGraph | None = None,
    suffix: str = "_degrees",
) -> pd.DataFrame:
    """Degrees of the source and target nodes of each edge.

    Returns:
        DataFrame with the index of df, and 2 columns named by adding suffix
        to the source and target column names"""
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
    target: str | None = None,
    *,
    graph: PandasGraph | None = None,
) -> pd.Series:
    """Boolean mask of the edges touching a node of degree 1.

    Arguments:
        df : edges
        source, target : node id columns
        graph : graph of the edges, built from source and target if None

    The 0.x form is_deadend(sources, targets, graph), with Series of node ids,
    is deprecated."""
    if isinstance(df, pd.Series):
        deprecated(
            "is_deadend(sources, targets, graph) is replaced by "
            "is_deadend(df, source, target, graph=graph)"
        )
        sources, targets, graph = df, source, target
        deg = graph.degree()
        ends = deg.index[deg.to_numpy() == 1]
        return sources.isin(ends) | targets.isin(ends)

    deg = _graph(df, source, target, graph).degree()
    ends = deg.index[deg.to_numpy() == 1]
    return df[source].isin(ends) | df[target].isin(ends)
