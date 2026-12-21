import pandas as pd

from pandasgraph.pandasgraph import PandasGraph


def components(
    df: pd.DataFrame,
    source: str,
    target: str | None,
    graph: PandasGraph | None = None,
) -> pd.Series:
    """Return a Series aligned on df with the component id of each edge.

    Target column is optional if graph is provided. If graph is None, create
    it based on source and target columns."""

    if graph is None:
        if target is None:
            raise ValueError("Target column must be provided if graph is None.")
        graph = PandasGraph(df[source], df[target])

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


def filter_components(
    df: pd.DataFrame,
    source: str,
    target: str,
    graph: PandasGraph | None = None,
    comp_size: int = 0,
) -> pd.DataFrame:
    """Keep the edges of the components with at least comp_size nodes.

    With comp_size=0 (default), keep the largest component only. If graph is
    None, create it based on source and target columns.
    """

    if graph is None:
        graph = PandasGraph(df[source], df[target])

    nodes = graph.components()

    if comp_size == 0:
        # component ids follow node order: the largest is not always 0
        largest = nodes.value_counts().idxmax()
        nodes = nodes.loc[nodes == largest].index
        df = df.loc[df[source].isin(nodes)]
    else:
        # find components with minimum size
        comp_counts = nodes.value_counts()
        valid_comps = comp_counts.loc[comp_counts >= comp_size].index
        nodes = nodes.loc[nodes.isin(valid_comps)].index

        df = df.loc[df[source].isin(nodes)]

    return df


def undirected_degrees(
    df: pd.DataFrame,
    source: str,
    target: str,
    graph: PandasGraph | None = None,
    suffix: str = "_degrees",
) -> pd.DataFrame:
    """Return a DataFrame with the same index as df, and 2 columns with the
    degrees of the source and target nodes, named by adding suffix to the
    source and target column names. If graph is None, create it based on
    source and target columns."""

    if graph is None:
        graph = PandasGraph(df[source], df[target])

    deg = graph.degree()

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


def is_deadend(sources: pd.Series, targets: pd.Series, graph: PandasGraph) -> pd.Series:
    """Return a boolean mask of the edges touching a node of degree 1"""
    deadend = graph.degree()
    deadend = deadend.loc[deadend == 1]

    mask = sources.isin(deadend.index)
    return mask | targets.isin(deadend.index)
