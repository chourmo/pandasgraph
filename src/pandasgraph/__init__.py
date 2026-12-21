"""Graphs from pandas edge lists, on scipy sparse matrices.

GeoPandasGraph and PointReachTable need geopandas and shapely, optional
dependencies (pip extra "geo"): they are imported on first use, so that
importing pandasgraph does not import geopandas.
"""

import importlib
from importlib.util import find_spec

from pandasgraph._deprecation import PandasGraphDeprecationWarning, deprecated
from pandasgraph.indicators import (
    components,
    filter_components,
    is_deadend,
    undirected_degrees,
)
from pandasgraph.merge import merge_chains
from pandasgraph.pandasgraph import PandasGraph, ReachTable
from pandasgraph.topology import first_last_points, topology

# names of the optional geo module, imported on first access
_GEO_NAMES = ("GeoPandasGraph", "PointReachTable")

# deprecated names: their module; MergeIds and graph_with_mask warn when
# called, szudzik_pairing when accessed
_DEPRECATED = {
    "MergeIds": "pandasgraph.merge",
    "graph_with_mask": "pandasgraph.pandasgraph",
    "szudzik_pairing": "pandasgraph.topology",
}


def __getattr__(name: str):
    if name in _DEPRECATED:
        if name == "szudzik_pairing":
            deprecated("pandasgraph.szudzik_pairing leaves the public API")
        return getattr(importlib.import_module(_DEPRECATED[name]), name)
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
    "PandasGraph",
    "PandasGraphDeprecationWarning",
    "ReachTable",
    "components",
    "filter_components",
    "first_last_points",
    "is_deadend",
    "merge_chains",
    "topology",
    "undirected_degrees",
]
# star imports get the geo names only if they can be imported
if find_spec("geopandas") is not None and find_spec("shapely") is not None:
    __all__ += list(_GEO_NAMES)
