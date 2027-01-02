"""Node ids of lines from their first and last points.

geopandas is only needed by the caller, to give a GeoSeries: importing this
module does not import it."""

from __future__ import annotations

import logging
from typing import TYPE_CHECKING

import numpy as np
import pandas as pd
import scipy.sparse as ss
from scipy.sparse.csgraph import connected_components
from scipy.spatial import KDTree

from pandasgraph._warnings import warn

if TYPE_CHECKING:
    import geopandas as gpd

logger = logging.getLogger(__name__)


def first_last_points(lines: gpd.GeoSeries, position: bool = False) -> pd.DataFrame:
    """First and last points of each line, in the order of lines.

    Parameters
    ----------
    lines : geopandas.GeoSeries
        LineStrings.
    position : bool
        If True, add a column type, "first" or "last".

    Returns
    -------
    pandas.DataFrame
        Columns geomid (the line's index label), x and y, and type if
        `position` is True.
    """
    # coordinates by position: lines sharing an index label stay apart
    coords = lines.reset_index(drop=True).get_coordinates()
    geom = coords.index.to_numpy()
    first = np.r_[True, geom[1:] != geom[:-1]]
    last = np.r_[geom[:-1] != geom[1:], True]

    nodes = coords.loc[first | last].reset_index(names="geomid")
    nodes["geomid"] = lines.index[nodes["geomid"].to_numpy()]

    if not position:
        return nodes

    nodes["type"] = "last"
    nodes.iloc[::2, nodes.columns.get_loc("type")] = "first"
    return nodes


def szudzik_pairing(x: pd.Series, y: pd.Series, scale: int = 10) -> np.ndarray:
    """Return a unique id by combining x and y, if float, multiply by scale
    and round to int"""

    def _to_int(value, scale):
        _val = value * scale
        _val = _val.round(0).astype("int64")
        return _val - _val.min()

    _x = _to_int(x, scale)
    _y = _to_int(y, scale)
    # the pairing is unique for non-negative integers: compare the shifted
    # values, not x and y
    results = _x * _x + _x + _y
    results.loc[_x < _y] = _y * _y + _x
    return pd.factorize(results)[0]


def check_lines(lines: gpd.GeoSeries) -> None:
    """Raise a TypeError if a geometry is not a LineString, a ValueError if a
    LineString is empty"""
    geo_types = lines.geom_type
    wrong = geo_types != "LineString"
    if wrong.any():
        found = geo_types.loc[wrong].fillna("None").unique()[:5].tolist()
        raise TypeError(f"Geometries must all be LineStrings, found {found}")
    if lines.is_empty.any():
        raise ValueError("Geometries must not be empty LineStrings")


def topology(
    gdf: gpd.GeoSeries, tolerance: int | float = 1
) -> tuple[pd.Series, pd.Series]:
    """Source and target node ids of LineStrings, from their first and
    last points.

    Points within tolerance of each other share the same node, and so do
    points joined by a chain of such points.

    Parameters
    ----------
    gdf : geopandas.GeoSeries
        LineStrings.
    tolerance : float
        Distance tolerance for snapping nodes together, in the units of the
        coordinates (degrees in a geographic CRS, with a warning).

    Returns
    -------
    source, target : pandas.Series
        Node ids with the index of `gdf`, numbered from 0 in the order of
        lines.

    Raises
    ------
    TypeError
        If a geometry is not a LineString.
    ValueError
        If a LineString is empty.
    """

    check_lines(gdf)
    if gdf.crs is not None and gdf.crs.is_geographic:
        warn(
            "Geographic CRS: tolerance is in degrees, project the lines to "
            "snap nodes by a distance in meters"
        )

    if len(gdf) == 0:
        empty = pd.Series([], index=gdf.index, dtype="int64", name="id")
        return empty, empty.copy()

    # first and last point of each line, on alternate rows
    nodes = first_last_points(gdf, position=False)

    # identical coordinates are the same point: factorize x + iy, a hash
    # table being much faster than sorting the rows with np.unique(axis=0)
    xy = nodes[["x", "y"]].to_numpy(dtype="float64")
    inverse, unique = pd.factorize(xy[:, 0] + 1j * xy[:, 1])
    points = np.column_stack([unique.real, unique.imag])

    # points within tolerance share a node: connected components of the
    # graph of close pairs, so that snapping is transitive
    pairs = KDTree(points).query_pairs(r=tolerance, output_type="ndarray")
    n = len(points)
    close = ss.coo_array(
        (np.ones(len(pairs)), (pairs[:, 0], pairs[:, 1])), shape=(n, n)
    )
    count, labels = connected_components(close, directed=False)
    logger.info(
        "topology: %d nodes from %d points, %d joined within %g",
        count,
        n,
        n - count,
        tolerance,
    )

    # node ids numbered in the order of lines
    ids = pd.factorize(labels[inverse])[0]

    starts = pd.Series(ids[::2], index=gdf.index, name="id")
    ends = pd.Series(ids[1::2], index=gdf.index, name="id")
    return starts, ends
