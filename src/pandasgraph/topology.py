import geopandas as gpd
import numpy as np
import pandas as pd
from scipy.spatial import KDTree


def first_last_points(lines: gpd.GeoSeries, position: bool = False) -> pd.DataFrame:
    nodes = lines.get_coordinates()
    nodes = nodes.reset_index(names="geomid")
    nodes = nodes.loc[
        (nodes.geomid != nodes.geomid.shift(1))
        | (nodes.geomid != nodes.geomid.shift(-1))
    ]
    nodes = nodes.reset_index(drop=True)

    if not position:
        return nodes

    nodes["type"] = "last"
    nodes.iloc[::2, nodes.columns.get_loc("type")] = "first"
    return nodes


def szudzik_pairing(x: pd.Series, y: pd.Series, scale: int = 10) -> pd.Series:
    """Return a unique id by combining x and y, if float, multiply by scale and round to int"""

    def _to_int(value, scale):
        _val = value * scale
        _val = _val.round(0).astype("int64")
        return _val - _val.min()

    _x = _to_int(x, scale)
    _y = _to_int(y, scale)
    results = _x * _x + _x + _y
    results.loc[x < y] = _y * _y + _x
    return pd.factorize(results)[0]


def topology(
    gdf: gpd.GeoSeries, tolerance: int | float = 1
) -> tuple[gpd.GeoSeries, gpd.GeoSeries]:
    """
    Return two Series for sources and targets to a GeoDataFrame of LineStrings based on intersections.

    Args:
        gdf : GeoSeries of LineStrings
        tolerance : distance tolerance for snapping nodes together
        source_col : name of the source column
        target_col : name of the target column

    Returns:
        Source and target Series aligned to gdf index
    """

    # check geometry types
    geo_types = gdf.geom_type
    if len(geo_types) > 1 and geo_types.iloc[0] != "LineString":
        raise AttributeError("Geometry must all be LineStrings")

    # Extract start and end points
    nodes = first_last_points(gdf, position=False)

    # add a unique id for x and y
    nodes["id"] = szudzik_pairing(nodes["x"], nodes["y"], scale=10)

    # Filter non duplicated coordinates
    pts = nodes[["x", "y", "id"]].drop_duplicates(subset="id", ignore_index=True)

    tree = KDTree(pts.set_index("id").to_numpy())
    pairs = tree.query_pairs(r=tolerance)

    # map pairs to pts index
    array = pts.index.to_numpy()
    mapper = {np.take(array, x[1]): np.take(array, x[0]) for x in pairs}

    nodes = pd.merge(nodes, pts, left_on="id", right_index=True, how="left")
    nodes["id"] = nodes["id"].replace(mapper)

    starts = nodes["id"].iloc[::2]
    starts.index = gdf.index
    ends = nodes["id"].iloc[1::2]
    ends.index = gdf.index

    # return by splitting odd and even rows, as start and end
    return starts, ends
