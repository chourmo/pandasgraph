"""Graphs with node coordinates: built from lines, with points snapped to
their nearest node"""

import logging
from functools import cached_property

import geopandas as gpd
import numpy as np
import pandas as pd
import shapely
from scipy.spatial import cKDTree

from pandasgraph._typing import ArrayLike
from pandasgraph._warnings import warn
from pandasgraph.pandasgraph import PandasGraph
from pandasgraph.topology import check_lines, topology
from pandasgraph.utils import check_direction

logger = logging.getLogger(__name__)


def _geoseries(points: gpd.GeoSeries | gpd.GeoDataFrame) -> gpd.GeoSeries:
    """The geometry of a GeoDataFrame, or a GeoSeries as given"""
    if isinstance(points, gpd.GeoDataFrame):
        return points.geometry
    if isinstance(points, gpd.GeoSeries):
        return points
    raise TypeError("points must be a GeoSeries or a GeoDataFrame")


def _check_crs(crs) -> None:
    """Raise a ValueError for a geographic CRS"""
    if crs is not None and crs.is_geographic:
        raise ValueError(
            "Geographic CRS: project to a CRS in meters, snap distances and "
            "speeds need one"
        )


def _values(frame: pd.DataFrame | pd.Series, value, name: str) -> np.ndarray | None:
    """One value per row of frame: a column name, a Series with the index of
    frame, an array of the same length, or a single value"""
    if value is None:
        return None
    if isinstance(value, str):
        if not isinstance(frame, pd.DataFrame) or value not in frame.columns:
            raise ValueError(f"Column {value} not found for {name}")
        return frame[value].to_numpy()
    if isinstance(value, pd.Series):
        if not value.index.equals(frame.index):
            raise ValueError(f"{name} must have the same index as the rows")
        return value.to_numpy()
    arr = np.asarray(value)
    if arr.ndim == 0:
        return np.full(len(frame), arr.item())
    if len(arr) != len(frame):
        raise ValueError(f"{name} must have one value per row")
    return arr


def _snap_costs(distance: np.ndarray, snap_speed: float | None) -> np.ndarray:
    """Cost of the snap distances: distance / snap_speed, 0 if no speed"""
    if snap_speed is None:
        return np.where(np.isfinite(distance), 0.0, np.inf)
    if not snap_speed > 0:
        raise ValueError("snap_speed must be positive")
    return distance / snap_speed


class GeoPandasGraph(PandasGraph):
    """A PandasGraph whose nodes have coordinates, in a projected CRS.

    Points (stops, addresses...) are snapped to their nearest node to start
    searches from them. Needs geopandas and shapely.

    Parameters
    ----------
    sources, targets, forward, backward, weights, reverse_weights, directed
        As in `PandasGraph`.
    node_points : geopandas.GeoSeries
        Points with node ids as index. Every node needs a point, other points
        are ignored.

    Attributes
    ----------
    crs : pyproj.CRS
        CRS of the node coordinates, never geographic.
    node_points : geopandas.GeoSeries
        Node Points, node ids as index.

    Raises
    ------
    ValueError
        If the CRS of `node_points` is geographic.

    See Also
    --------
    GeoPandasGraph.from_lines : The graph of a GeoDataFrame of lines.
    """

    def __init__(
        self,
        sources: pd.Series,
        targets: pd.Series,
        *,
        node_points: gpd.GeoSeries,
        forward: pd.Series | None = None,
        backward: pd.Series | None = None,
        weights: pd.Series | None = None,
        reverse_weights: pd.Series | None = None,
        directed: bool | None = None,
    ):
        points = _geoseries(node_points)
        _check_crs(points.crs)
        if points.index.has_duplicates:
            raise ValueError("node_points must have one point per node id")

        super().__init__(
            sources,
            targets,
            forward=forward,
            backward=backward,
            weights=weights,
            reverse_weights=reverse_weights,
            directed=directed,
        )
        self.crs = points.crs

        real = self.nodes.to_numpy()
        pos = points.index.get_indexer(real)
        if (pos < 0).any():
            missing = real[pos < 0][:5]
            raise ValueError(f"Nodes without point: {missing.tolist()}")
        geoms = points.to_numpy()[pos]
        if not ((shapely.get_type_id(geoms) == 0) & ~shapely.is_empty(geoms)).all():
            raise TypeError("node_points must be non-empty Points")

        # coordinates of the real nodes, by internal index
        self._xy = shapely.get_coordinates(geoms)

    @classmethod
    def from_lines(
        cls,
        lines: gpd.GeoDataFrame,
        source: str | pd.Series | None = "from",
        target: str | pd.Series | None = "to",
        *,
        weights: str | pd.Series | ArrayLike | None = None,
        reverse_weights: str | pd.Series | ArrayLike | None = None,
        forward: str | pd.Series | ArrayLike | None = None,
        backward: str | pd.Series | ArrayLike | None = None,
        directed: bool = False,
        tolerance: float | None = None,
        mask: str | pd.Series | ArrayLike | None = None,
    ) -> "GeoPandasGraph":
        """Create a GeoPandasGraph from a GeoDataFrame of LineStrings, one
        row per edge.

        Each of `source`, `target`, `weights`, `reverse_weights`, `forward`,
        `backward` and `mask` is a column name, a Series with the index of
        `lines` or an array, or None.

        A node's point is the first or last point of the first line that has
        it, sources first. Arcs with a NaN or infinite weight are dropped, and
        so are lines left without any arc: points are then only snapped to
        nodes that lead somewhere.

        Parameters
        ----------
        lines : geopandas.GeoDataFrame
            LineStrings, one per edge.
        source, target : str, pandas.Series or array-like, optional
            Node ids of the first and last point of each line. With both None,
            they are computed by `topology`.
        weights, reverse_weights, forward, backward : optional
            As in `PandasGraph`.
        directed : bool
            If True, each line is a one-way arc from source to target, instead
            of `forward` and `backward`.
        tolerance : float, optional
            With `source` and `target` None, the tolerance of `topology`, 1 by
            default.
        mask : str, pandas.Series or array-like, optional
            Booleans, keep only these lines.

        Returns
        -------
        GeoPandasGraph

        Raises
        ------
        ValueError
            If the CRS of `lines` is geographic.
        """
        if not isinstance(lines, gpd.GeoDataFrame):
            raise TypeError("lines must be a GeoDataFrame")
        _check_crs(lines.crs)
        if (source is None) != (target is None):
            raise ValueError("Give both source and target, or neither")
        if tolerance is not None and source is not None:
            raise ValueError("tolerance is only used without source and target")
        if (forward is None) != (backward is None):
            raise ValueError("Give both forward and backward, or neither")
        if directed and forward is not None:
            raise ValueError("directed=True already sets forward and backward")

        # values first, aligned on all lines, then the lines kept
        values = {
            name: _values(lines, value, name)
            for name, value in (
                ("source", source),
                ("target", target),
                ("weights", weights),
                ("reverse_weights", reverse_weights),
                ("forward", forward),
                ("backward", backward),
                ("mask", mask),
            )
        }
        given = len(lines)
        if values["mask"] is not None:
            keep = values.pop("mask").astype(bool)
            lines = lines.loc[keep]
            values = {k: v if v is None else v[keep] for k, v in values.items()}

        check_lines(lines.geometry)
        if source is None:
            sources, targets = topology(
                lines.geometry, 1 if tolerance is None else tolerance
            )
            values["source"], values["target"] = sources.to_numpy(), targets.to_numpy()

        n = len(lines)
        fwd, bwd = values["forward"], values["backward"]
        if directed:
            fwd, bwd = np.ones(n, dtype=bool), np.zeros(n, dtype=bool)
        elif fwd is not None:
            fwd, bwd = fwd.astype(bool), bwd.astype(bool)

        # drop the arcs without a finite weight, then the lines without arcs
        w, rw = values["weights"], values["reverse_weights"]
        if w is not None:
            w = pd.to_numeric(pd.Series(w)).to_numpy(dtype=float, na_value=np.nan)
        if rw is not None:
            rw = pd.to_numeric(pd.Series(rw)).to_numpy(dtype=float, na_value=np.nan)
        if fwd is None:
            usable = np.ones(n, dtype=bool) if w is None else np.isfinite(w)
        else:
            if w is not None:
                fwd = fwd & np.isfinite(w)
                bwd = bwd & np.isfinite(w if rw is None else rw)
            usable = fwd | bwd
        if not usable.any():
            raise ValueError("No line left with an arc to travel")
        logger.info(
            "from_lines: %d lines of %d out of the mask, %d without an arc to travel",
            given - n,
            given,
            n - int(usable.sum()),
        )

        def _series(arr):
            return None if arr is None else pd.Series(arr[usable])

        geoms = lines.geometry.to_numpy()[usable]
        ids = np.r_[values["source"][usable], values["target"][usable]]
        points = np.r_[shapely.get_point(geoms, 0), shapely.get_point(geoms, -1)]
        first = ~pd.Index(ids).duplicated()
        node_points = gpd.GeoSeries(
            points[first], index=pd.Index(ids[first], name="node"), crs=lines.crs
        )
        return cls(
            _series(values["source"]),
            _series(values["target"]),
            node_points=node_points,
            forward=_series(fwd),
            backward=_series(bwd),
            weights=_series(w),
            reverse_weights=_series(rw),
        )

    # ----------------------------------------------------------------------------------
    # Node geometry

    @property
    def node_points(self) -> gpd.GeoSeries:
        """Points of the nodes, node ids as index, without multigraph dummy
        nodes."""
        return gpd.GeoSeries.from_xy(
            self._xy[:, 0], self._xy[:, 1], index=self.nodes, crs=self.crs
        )

    def to_geodataframe(self, values: pd.Series | pd.DataFrame) -> gpd.GeoDataFrame:
        """Values with the point of their node as geometry.

        Parameters
        ----------
        values : pandas.Series or pandas.DataFrame
            Indexed by node ids, or by a MultiIndex whose last level is node
            ids.

        Returns
        -------
        geopandas.GeoDataFrame
            `values` with a geometry column of node Points.
        """
        frame = values.to_frame() if isinstance(values, pd.Series) else values.copy()
        ids = values.index.get_level_values(-1).to_numpy()
        if len(ids) == 0:
            ids = ids.astype(np.int64)
        xy = self._xy[self.to_internal(ids)]
        return gpd.GeoDataFrame(
            frame,
            geometry=gpd.points_from_xy(xy[:, 0], xy[:, 1], crs=self.crs),
            crs=self.crs,
        )

    # ----------------------------------------------------------------------------------
    # Snap

    @cached_property
    def _snap_tree(self) -> tuple[cKDTree, np.ndarray]:
        """KD-tree of the node points, and the internal index of each point"""
        internal = np.arange(self._n_real)
        return cKDTree(self._xy), internal

    def _snap_internal(
        self, points: gpd.GeoSeries, max_distance: float | None
    ) -> tuple[np.ndarray, np.ndarray]:
        """Internal index of the nearest node of each point (-1 if none
        within max_distance) and its distance (inf if none)"""
        if self.crs is not None and points.crs is not None and points.crs != self.crs:
            points = points.to_crs(self.crs)
        geoms = points.to_numpy()
        types = shapely.get_type_id(geoms)
        # -1: missing geometry, not snapped like an empty point
        if not np.isin(types, (-1, 0)).all():
            raise TypeError("points must be Points")

        if max_distance is None:
            max_distance = np.inf
        valid = (types == 0) & ~shapely.is_empty(geoms)
        xy = np.full((len(geoms), 2), np.nan)
        xy[valid] = shapely.get_coordinates(geoms[valid])
        valid &= np.isfinite(xy).all(axis=1)
        node = np.full(len(xy), -1, dtype=np.int64)
        distance = np.full(len(xy), np.inf)
        if valid.any():
            tree, internal = self._snap_tree
            # the KD-tree keeps distances strictly below its bound: include
            # the points at max_distance
            d, i = tree.query(
                xy[valid], distance_upper_bound=np.nextafter(max_distance, np.inf)
            )
            ok = np.isfinite(d)
            rows = np.flatnonzero(valid)[ok]
            node[rows] = internal[i[ok]]
            distance[rows] = d[ok]
        far = int((node < 0).sum())
        if far:
            logger.info(
                "%d points of %d without node within %g", far, len(node), max_distance
            )
        return node, distance

    def snap(
        self,
        points: gpd.GeoSeries | gpd.GeoDataFrame,
        *,
        max_distance: float | None = None,
    ) -> pd.DataFrame:
        """Nearest node of each point, within max_distance.

        Points are projected to the CRS of the graph if both have one.
        Missing or empty points are not snapped.

        Parameters
        ----------
        points : geopandas.GeoSeries or geopandas.GeoDataFrame
            Points.
        max_distance : float, optional
            Maximum distance from a point to its node, no maximum if None.

        Returns
        -------
        pandas.DataFrame
            The index of `points`, columns node (Int64 for integer ids, NA if
            no node within `max_distance`) and distance (NaN if none).
        """
        geoms = _geoseries(points)
        node, distance = self._snap_internal(geoms, max_distance)
        ok = node >= 0
        ids = self.to_external(node, guard=-1)
        if ids.dtype.kind in "iu":
            ids = pd.array(ids, dtype="Int64")
            ids[~ok] = pd.NA
        else:
            ids = pd.array(np.where(ok, ids, None))
        return pd.DataFrame(
            {"node": ids, "distance": np.where(ok, distance, np.nan)},
            index=geoms.index,
        )

    # ----------------------------------------------------------------------------------
    # Reach from points

    def reach_points(
        self,
        points: gpd.GeoSeries | gpd.GeoDataFrame,
        *,
        costs: float | str | pd.Series | ArrayLike = 0.0,
        limit: float | None = None,
        direction: str = "to",
        max_snap: float | None = None,
        snap_speed: float | None = None,
        group: str | pd.Series | ArrayLike | None = None,
        chunk_size: int | None = None,
    ) -> gpd.GeoDataFrame:
        """Nodes reached from points left at costs.

        Each point is snapped to its nearest node, then searched from as in
        `PandasGraph.reach`.

        Parameters
        ----------
        points : geopandas.GeoSeries or geopandas.GeoDataFrame
            Points.
        costs : float, str, pandas.Series or array-like
            Cost of each point (finite, >= 0): one value, a column name, a
            Series with the index of `points`, or an array.
        limit : float, optional
            None for no limit, or the maximum cost of a node.
        direction : {"to", "from"}
            "to" (default) for costs from the points to each node, "from" for
            costs from each node to the points, such as the time to the
            nearest equipment on a directed graph.
        max_snap : float, optional
            Maximum distance from a point to its node, points further from
            any node are ignored; no maximum if None.
        snap_speed : float, optional
            The start cost of a point adds its distance to its node divided by
            `snap_speed`. None: no cost to snap.
        group : str, pandas.Series or array-like, optional
            One search per group: a column name, a Series with the index of
            `points`, or an array. None: a single search.
        chunk_size : int, optional
            Number of groups computed at once.

        Returns
        -------
        geopandas.GeoDataFrame
            Columns [group,] node, cost and the node Point, ordered by group,
            in order of first appearance, then node id.
        """
        direction = check_direction(direction)
        geoms = _geoseries(points)
        start = _values(points, costs, "costs").astype(float)
        node, distance = self._snap_internal(geoms, max_snap)
        ok = node >= 0
        start = start[ok] + _snap_costs(distance[ok], snap_speed)
        ids = self._external_map[node[ok]]

        if group is None:
            index = pd.Index(ids, name="node")
        else:
            name = group if isinstance(group, str) else getattr(group, "name", None)
            groups = _values(points, group, "group")[ok]
            index = pd.MultiIndex.from_arrays(
                [groups, ids], names=["group" if name is None else name, "node"]
            )
        res = self.reach(
            pd.Series(start, index=index),
            limit=limit,
            direction=direction,
            chunk_size=chunk_size,
        )
        return self.to_geodataframe(res).reset_index()

    def points_reach_table(
        self,
        points: gpd.GeoSeries | gpd.GeoDataFrame,
        limit: float | None,
        *,
        direction: str = "to",
        max_snap: float | None = None,
        snap_speed: float | None = None,
        chunk_size: int | None = None,
    ) -> "PointReachTable":
        """Costs from each point to the nodes it reaches within limit, snap
        included, to be combined many times with point costs by
        `PointReachTable.combine`.

        Parameters
        ----------
        points : geopandas.GeoSeries or geopandas.GeoDataFrame
            Points, labelled by their index.
        limit : float or None
            Maximum cost stored, snap included, None for no limit.
        direction : {"to", "from"}
            "from" for costs from each node to the points, as in
            `reach_points`.
        max_snap, snap_speed, chunk_size : optional
            As in `reach_points`.

        Returns
        -------
        PointReachTable
        """
        return PointReachTable(
            self,
            points,
            limit,
            direction=check_direction(direction),
            max_snap=max_snap,
            snap_speed=snap_speed,
            chunk_size=chunk_size,
        )

    # ----------------------------------------------------------------------------------
    # Aggregate from points

    def aggregate_points(
        self,
        points: gpd.GeoDataFrame,
        values: str | list[str],
        distance: float | list[float],
        *,
        max_snap: float | None = None,
        **kwargs,
    ) -> gpd.GeoDataFrame:
        """Aggregate, for every node, the values of the points whose node is
        within distance.

        Each point is snapped to its nearest node, then aggregated as in
        `PandasGraph.aggregate`.

        Parameters
        ----------
        points : geopandas.GeoDataFrame
            Points.
        values : str or list of str
            Column name, or list of column names, of `points`.
        distance : float or list of float
            Maximum distance, or a list of distances.
        max_snap : float, optional
            Maximum distance from a point to its node, points further from
            any node are ignored, with a warning; no maximum if None.
        **kwargs
            agg, decay, direction, engine... of `PandasGraph.aggregate`.

        Returns
        -------
        geopandas.GeoDataFrame
            Columns node, one column per value column, named
            "{column}_{distance}" for a list of distances, and the node Point.
        """
        if not isinstance(points, gpd.GeoDataFrame):
            raise TypeError("points must be a GeoDataFrame")
        columns = [values] if isinstance(values, str) else list(values)
        missing = [col for col in columns if col not in points.columns]
        if missing:
            raise ValueError(f"Columns not found in points: {missing}")

        node, _ = self._snap_internal(points.geometry, max_snap)
        ok = node >= 0
        if not ok.all():
            warn(
                f"{int((~ok).sum())} points further than max_snap from any node "
                "are ignored"
            )
        frame = pd.DataFrame(
            points.loc[ok, columns].to_numpy(dtype=np.float64, na_value=np.nan),
            index=pd.Index(self._external_map[node[ok]], name="node"),
            columns=columns,
        )
        res = self.aggregate(frame, distance, **kwargs)
        if isinstance(res.columns, pd.MultiIndex):
            res.columns = [f"{col}_{dist:g}" for col, dist in res.columns]
        return self.to_geodataframe(res).reset_index()


class PointReachTable:
    """Costs from points to the nodes they reach within a limit, snap to
    their nearest node included.

    Built by `GeoPandasGraph.points_reach_table`: one `ReachTable` row per
    distinct node of the points.

    Parameters
    ----------
    graph : GeoPandasGraph
        The graph searched.
    points, limit, direction, max_snap, snap_speed, chunk_size
        As in `GeoPandasGraph.points_reach_table`.

    Attributes
    ----------
    graph : GeoPandasGraph
        The graph searched.
    labels : pandas.Index
        Point labels.
    table : ReachTable
        Costs from the distinct nodes of the points.
    point_node : numpy.ndarray
        Row of each point in `table`, -1 if the point has no node within
        `max_snap`, or a snap cost above `limit`.
    point_snap : numpy.ndarray
        Snap cost of each point, inf if it has no row.
    """

    def __init__(
        self,
        graph: GeoPandasGraph,
        points: gpd.GeoSeries | gpd.GeoDataFrame,
        limit: float | None,
        *,
        direction: str = "to",
        max_snap: float | None = None,
        snap_speed: float | None = None,
        chunk_size: int | None = None,
    ):
        geoms = _geoseries(points)
        if geoms.index.has_duplicates:
            raise ValueError("Point labels must be unique")
        self.graph = graph
        self.labels = pd.Index(geoms.index)
        limit = graph._limit(limit)

        node, distance = graph._snap_internal(geoms, max_snap)
        snap = _snap_costs(distance, snap_speed)
        ok = (node >= 0) & (snap <= limit)
        nodes, inverse = np.unique(node[ok], return_inverse=True)
        self.table = graph.reach_table(
            graph._external_map[nodes],
            limit,
            direction=check_direction(direction),
            chunk_size=chunk_size,
        )
        self.point_node = np.full(len(node), -1, dtype=np.int64)
        self.point_node[ok] = inverse
        self.point_snap = np.where(ok, snap, np.inf)

    @property
    def limit(self) -> float:
        """Maximum cost stored, snap included."""
        return self.table.limit

    @property
    def direction(self) -> str:
        """ "to" for costs from the points to the nodes, "from" for costs from
        the nodes to the points."""
        return self.table.direction

    def __len__(self) -> int:
        return len(self.labels)

    def __repr__(self) -> str:
        snapped = int((self.point_node >= 0).sum())
        return (
            f"PointReachTable({len(self.labels)} points, {snapped} snapped, "
            f"{len(self.table)} nodes, limit={self.limit})"
        )

    @property
    def nbytes(self) -> int:
        """Memory used by the table and the point arrays, in bytes."""
        return self.table.nbytes + self.point_node.nbytes + self.point_snap.nbytes

    def combine(
        self,
        labels: pd.Index | ArrayLike,
        *,
        costs: float | pd.Series | ArrayLike = 0.0,
        limit: float | None = None,
        cap: float | None = None,
        group: pd.Series | ArrayLike | None = None,
    ) -> pd.Series:
        """Lowest cost of every node reached from points left at costs.

        A node's cost is the lowest, over the points, of the point's cost
        plus its snap cost plus the table cost from its node, if snap and
        table costs are within cap, and the total within limit. Labels not in
        the table, and points without a node, are ignored.

        Parameters
        ----------
        labels : array-like or pandas.Index
            Point labels, repeated as needed.
        costs : float, array-like or pandas.Series
            Cost of each label (finite, >= 0), or one for all.
        limit : float, optional
            None for no limit, or the maximum cost of a node.
        cap : float, optional
            Maximum cost from a point, snap included, by default the table
            limit.
        group : array-like or pandas.Series, optional
            One search per group, a group per label. None: a single search.

        Returns
        -------
        pandas.Series
            Series "cost" indexed by node ids, or by (group, node) ids,
            ordered by group, in order of first appearance, then by node id.

        Raises
        ------
        ValueError
            If `cap` is above the table limit.
        """
        limit = PandasGraph._limit(limit)
        cap = self.limit if cap is None else float(cap)
        if cap > self.limit:
            raise ValueError(f"cap {cap} is above the table limit {self.limit}")

        labels = np.asarray(labels)
        frame = pd.DataFrame(index=pd.RangeIndex(len(labels)))
        costs = _values(frame, np.asarray(costs), "costs").astype(float)
        if not (np.isfinite(costs) & (costs >= 0)).all():
            raise ValueError("Costs must be finite and non-negative")

        pos = self.labels.get_indexer(labels)
        known = pos >= 0
        row = np.where(known, self.point_node[pos], -1)
        snap = np.where(known, self.point_snap[pos], np.inf)
        start = costs + snap
        ok = (row >= 0) & (snap <= cap) & (start <= limit)

        if group is None:
            codes, group_labels, names = np.zeros(ok.sum(), np.int64), None, ["node"]
        else:
            name = getattr(group, "name", None)
            groups = _values(frame, np.asarray(group), "group")[ok]
            codes, group_labels = pd.factorize(groups, use_na_sentinel=False)
            names = ["group" if name is None else name, "node"]

        codes, nodes, total = self.table._lowest_costs(
            row[ok], codes, start[ok], cap - snap[ok], limit
        )
        return self.graph._reach_series(codes, group_labels, nodes, total, names)
