"""Graphs from pandas edge lists, on scipy sparse matrices.

GeoPandasGraph and PointReachTable need geopandas and shapely, optional
dependencies (pip extra "geo"): they are imported on first use, so that
importing pandasgraph does not import geopandas.
"""

import importlib
import logging
from importlib.util import find_spec

from pandasgraph._deprecation import PandasGraphDeprecationWarning
from pandasgraph.arcgraph import ArcGraph, arc_links, route_parts
from pandasgraph.indicators import (
    components,
    filter_components,
    is_deadend,
    undirected_degrees,
)
from pandasgraph.logs import LOGGER, report
from pandasgraph.merge import directed_chains, merge_chains, node_groups, split_edges
from pandasgraph.nodeedges import NodeEdges
from pandasgraph.pandasgraph import PandasGraph, ReachTable
from pandasgraph.topology import first_last_points, topology
from pandasgraph.ways import lowest_cost_ways

# a library only adds a NullHandler: the application chooses where the log goes
logging.getLogger(LOGGER).addHandler(logging.NullHandler())

# names of the optional geo module, imported on first access
_GEO_NAMES = ("GeoPandasGraph", "PointReachTable")


def __getattr__(name: str):
    if name not in _GEO_NAMES:
        raise AttributeError(f"module 'pandasgraph' has no attribute {name!r}")
    try:
        module = importlib.import_module("pandasgraph.geograph")
    except ImportError as error:
        raise ImportError(
            f"pandasgraph.{name} needs geopandas and shapely: install them, "
            "or pandasgraph[geo] with pip"
        ) from error
    value = getattr(module, name)
    globals()[name] = value
    return value


def __dir__() -> list[str]:
    return sorted(__all__)


__all__ = [
    "ArcGraph",
    "NodeEdges",
    "PandasGraph",
    "PandasGraphDeprecationWarning",
    "ReachTable",
    "arc_links",
    "components",
    "directed_chains",
    "filter_components",
    "first_last_points",
    "is_deadend",
    "lowest_cost_ways",
    "merge_chains",
    "node_groups",
    "report",
    "route_parts",
    "split_edges",
    "topology",
    "undirected_degrees",
]
# star imports get the geo names only if they can be imported
if find_spec("geopandas") is not None and find_spec("shapely") is not None:
    __all__ += list(_GEO_NAMES)
