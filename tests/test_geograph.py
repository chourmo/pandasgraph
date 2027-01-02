"""Tests for GeoPandasGraph, PointReachTable and the optional geo import."""

import subprocess
import sys

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
import shapely
from shapely.geometry import LineString, Point, Polygon

from pandasgraph import GeoPandasGraph, PointReachTable

CRS = 2154

# -------------------------------------------------------------------------------------
# Fixtures


def _chain_lines(**columns) -> gpd.GeoDataFrame:
    """0 - 1 - 2 - 3 along the x axis, 100 m per line"""
    geoms = [LineString([(100 * i, 0), (100 * (i + 1), 0)]) for i in range(3)]
    data = {"from": [0, 1, 2], "to": [1, 2, 3], **columns}
    return gpd.GeoDataFrame(data, geometry=geoms, crs=CRS)


@pytest.fixture
def chain():
    return GeoPandasGraph.from_lines(_chain_lines(t=[10.0, 20.0, 30.0]), weights="t")


def _grid_lines(k: int = 12, seed: int = 0) -> gpd.GeoDataFrame:
    """Grid of k x k nodes, 100 m apart with some noise, random times"""
    rng = np.random.default_rng(seed)
    ids = np.arange(k * k).reshape(k, k)
    s = np.r_[ids[:, :-1].ravel(), ids[:-1, :].ravel()]
    t = np.r_[ids[:, 1:].ravel(), ids[1:, :].ravel()]
    xy = np.column_stack([ids.ravel() % k, ids.ravel() // k]) * 100.0
    xy += rng.normal(0, 5, xy.shape)
    return gpd.GeoDataFrame(
        {"from": s, "to": t, "time": rng.uniform(20, 120, len(s))},
        geometry=shapely.linestrings(np.stack([xy[s], xy[t]], axis=1)),
        crs=CRS,
    )


def _points(n: int, seed: int = 1, extent: float = 1100) -> gpd.GeoSeries:
    rng = np.random.default_rng(seed)
    return gpd.GeoSeries(
        gpd.points_from_xy(rng.uniform(0, extent, n), rng.uniform(0, extent, n)),
        index=[f"p{i}" for i in range(n)],
        crs=CRS,
    )


@pytest.fixture(params=[False, True], ids=["undirected", "directed"])
def grid(request):
    return GeoPandasGraph.from_lines(
        _grid_lines(), weights="time", directed=request.param
    )


# -------------------------------------------------------------------------------------
# Construction


class TestFromLines:
    def test_node_points(self, chain):
        points = chain.node_points
        assert points.crs == CRS
        assert points.index.name == "node"
        assert points.to_dict() == {i: Point(100 * i, 0) for i in range(4)}

    def test_first_line_gives_the_point(self):
        """A node with two positions keeps its first one, sources first."""
        lines = gpd.GeoDataFrame(
            {"from": [0, 1], "to": [1, 2]},
            geometry=[LineString([(0, 0), (10, 0)]), LineString([(11, 0), (20, 0)])],
            crs=CRS,
        )
        g = GeoPandasGraph.from_lines(lines)
        assert g.node_points.loc[1] == Point(11, 0)

    def test_weights(self, chain):
        res = chain.reach(pd.Series([0.0], index=[0]))
        assert res.to_dict() == {0: 0.0, 1: 10.0, 2: 30.0, 3: 60.0}
        assert chain.weighted and not chain.directed

    def test_topology(self):
        lines = _chain_lines().drop(columns=["from", "to"])
        g = GeoPandasGraph.from_lines(lines, source=None, target=None)
        assert sorted(g.nodes) == [0, 1, 2, 3]
        assert g.node_points.loc[3] == Point(300, 0)

    def test_topology_tolerance(self):
        lines = gpd.GeoDataFrame(
            geometry=[LineString([(0, 0), (10, 0)]), LineString([(10.5, 0), (20, 0)])],
            crs=CRS,
        )
        assert len(GeoPandasGraph.from_lines(lines, None, None).nodes) == 3
        g = GeoPandasGraph.from_lines(lines, None, None, tolerance=0.1)
        assert len(g.nodes) == 4

    def test_directed(self, chain):
        g = GeoPandasGraph.from_lines(
            _chain_lines(t=[10.0, 20.0, 30.0]), weights="t", directed=True
        )
        assert g.directed
        assert g.reach(pd.Series([0.0], index=[1])).to_dict() == {
            1: 0.0,
            2: 20.0,
            3: 50.0,
        }

    def test_non_finite_weights_dropped(self):
        g = GeoPandasGraph.from_lines(_chain_lines(t=[10.0, 20.0, np.nan]), weights="t")
        assert sorted(g.nodes) == [0, 1, 2]
        assert sorted(g.node_points.index) == [0, 1, 2]

    def test_one_way_without_reverse_weight(self):
        lines = _chain_lines(
            t=[10.0, 20.0, 30.0],
            r=[5.0, np.nan, np.inf],
            fwd=[True, True, True],
            bwd=[True, True, False],
        )
        g = GeoPandasGraph.from_lines(
            lines, weights="t", reverse_weights="r", forward="fwd", backward="bwd"
        )
        assert g.reach(pd.Series([0.0], index=[3])).to_dict() == {3: 0.0}
        res = g.reach(pd.Series([0.0], index=[1]))
        assert res.to_dict() == {0: 5.0, 1: 0.0, 2: 20.0, 3: 50.0}

    def test_mask_and_series(self):
        lines = _chain_lines().set_index(pd.Index([7, 8, 9]))
        weights = pd.Series([1.0, 2.0, 3.0], index=lines.index)
        mask = pd.Series([True, True, False], index=lines.index)
        g = GeoPandasGraph.from_lines(lines, weights=weights, mask=mask)
        assert sorted(g.nodes) == [0, 1, 2]
        assert g.reach(pd.Series([0.0], index=[0])).to_dict() == {
            0: 0.0,
            1: 1.0,
            2: 3.0,
        }

    def test_mask_skips_other_geometries(self):
        lines = _chain_lines()
        lines.loc[2, "geometry"] = Point(0, 0)
        g = GeoPandasGraph.from_lines(lines, mask=np.array([True, True, False]))
        assert sorted(g.nodes) == [0, 1, 2]

    def test_series_with_other_index(self):
        lines = _chain_lines().set_index(pd.Index([7, 8, 9]))
        with pytest.raises(ValueError, match="same index"):
            GeoPandasGraph.from_lines(lines, weights=pd.Series([1.0] * 3))

    @pytest.mark.parametrize(
        "kwargs, match",
        [
            ({"source": None}, "both source and target"),
            ({"tolerance": 1}, "tolerance"),
            ({"forward": "f"}, "both forward and backward"),
            ({"forward": "f", "backward": "f", "directed": True}, "directed"),
            ({"weights": "missing"}, "Column missing"),
            ({"weights": [1.0]}, "one value per row"),
        ],
    )
    def test_argument_errors(self, kwargs, match):
        lines = _chain_lines(f=[True] * 3)
        with pytest.raises(ValueError, match=match):
            GeoPandasGraph.from_lines(lines, **kwargs)

    def test_geographic_crs(self):
        with pytest.raises(ValueError, match="Geographic CRS"):
            GeoPandasGraph.from_lines(_chain_lines().set_crs(4326, allow_override=True))

    def test_not_lines(self):
        lines = _chain_lines()
        lines.loc[1, "geometry"] = Polygon([(0, 0), (1, 0), (1, 1)])
        with pytest.raises(TypeError, match="LineStrings"):
            GeoPandasGraph.from_lines(lines)
        with pytest.raises(TypeError, match="GeoDataFrame"):
            GeoPandasGraph.from_lines(pd.DataFrame(lines))

    def test_no_usable_line(self):
        with pytest.raises(ValueError, match="No line left"):
            GeoPandasGraph.from_lines(_chain_lines(t=[np.nan] * 3), weights="t")


class TestConstructor:
    def _points(self, ids):
        return gpd.GeoSeries([Point(i, 0) for i in ids], index=pd.Index(ids), crs=CRS)

    def test_extra_points_ignored(self):
        g = GeoPandasGraph(
            pd.Series([0]), pd.Series([1]), node_points=self._points([0, 1, 5])
        )
        assert sorted(g.node_points.index) == [0, 1]

    def test_missing_point(self):
        with pytest.raises(ValueError, match="Nodes without point: \\[1\\]"):
            GeoPandasGraph(
                pd.Series([0]), pd.Series([1]), node_points=self._points([0])
            )

    def test_duplicated_point(self):
        with pytest.raises(ValueError, match="one point per node"):
            GeoPandasGraph(
                pd.Series([0]), pd.Series([1]), node_points=self._points([0, 1, 1])
            )

    def test_not_points(self):
        points = gpd.GeoSeries([Point(0, 0), LineString([(0, 0), (1, 1)])], crs=CRS)
        with pytest.raises(TypeError, match="Points"):
            GeoPandasGraph(pd.Series([0]), pd.Series([1]), node_points=points)

    def test_geographic_crs(self):
        points = self._points([0, 1]).set_crs(4326, allow_override=True)
        with pytest.raises(ValueError, match="Geographic CRS"):
            GeoPandasGraph(pd.Series([0]), pd.Series([1]), node_points=points)

    def test_geodataframe_points(self):
        points = gpd.GeoDataFrame(geometry=self._points([0, 1]))
        g = GeoPandasGraph(pd.Series([0]), pd.Series([1]), node_points=points)
        assert g.crs == CRS

    def test_multigraph_dummy_nodes(self):
        g = GeoPandasGraph(
            pd.Series([0, 0]),
            pd.Series([1, 1]),
            node_points=self._points([0, 1]),
            weights=pd.Series([2.0, 1.0]),
        )
        assert g.multigraph
        assert sorted(g.node_points.index) == [0, 1]
        assert g.snap(gpd.GeoSeries([Point(0.9, 0)], crs=CRS))["node"].tolist() == [1]


class TestToGeodataframe:
    def test_series(self, chain):
        res = chain.to_geodataframe(pd.Series([1.0, 2.0], index=[3, 0], name="v"))
        assert isinstance(res, gpd.GeoDataFrame)
        assert res.crs == CRS
        assert res["v"].tolist() == [1.0, 2.0]
        assert res.geometry.tolist() == [Point(300, 0), Point(0, 0)]

    def test_multiindex(self, chain):
        idx = pd.MultiIndex.from_tuples([("a", 1), ("b", 2)], names=["g", "node"])
        res = chain.to_geodataframe(pd.DataFrame({"v": [1, 2]}, index=idx))
        assert res.index.equals(idx)
        assert res.geometry.tolist() == [Point(100, 0), Point(200, 0)]

    def test_unknown_node(self, chain):
        with pytest.raises(ValueError, match="Nodes not in graph"):
            chain.to_geodataframe(pd.Series([1.0], index=[9]))


# -------------------------------------------------------------------------------------
# Snap


class TestSnap:
    def test_nearest_node(self, chain):
        points = gpd.GeoSeries(
            [Point(10, 5), Point(260, 0), Point(1000, 0)],
            index=["a", "b", "c"],
            crs=CRS,
        )
        res = chain.snap(points)
        assert res.index.tolist() == ["a", "b", "c"]
        assert res["node"].tolist() == [0, 3, 3]
        assert np.allclose(res["distance"], [np.hypot(10, 5), 40, 700])
        assert res["node"].dtype == "Int64"

    def test_max_distance_inclusive(self, chain):
        points = gpd.GeoSeries([Point(40, 0), Point(240, 0.1)], crs=CRS)
        res = chain.snap(points, max_distance=40)
        assert res["node"].tolist() == [0, pd.NA]
        assert res["distance"].iloc[0] == 40
        assert np.isnan(res["distance"].iloc[1])

    def test_missing_and_empty_points(self, chain):
        points = gpd.GeoSeries([None, Point(), Point(0, 0)], crs=CRS)
        assert chain.snap(points)["node"].tolist() == [pd.NA, pd.NA, 0]

    def test_reprojected(self, chain):
        points = gpd.GeoSeries([Point(200, 3)], crs=CRS).to_crs(4326)
        res = chain.snap(gpd.GeoDataFrame(geometry=points))
        assert res["node"].tolist() == [2]
        assert np.isclose(res["distance"].iloc[0], 3, atol=1e-3)

    def test_not_points(self, chain):
        with pytest.raises(TypeError, match="Points"):
            chain.snap(gpd.GeoSeries([LineString([(0, 0), (1, 1)])], crs=CRS))
        with pytest.raises(TypeError, match="GeoSeries"):
            chain.snap([Point(0, 0)])


# -------------------------------------------------------------------------------------
# Reach from points


def _manual_reach(g, points, costs, limit, max_snap, snap_speed):
    """snap, then reach"""
    snapped = g.snap(points, max_distance=max_snap)
    ok = snapped["node"].notna().to_numpy()
    start = (
        np.asarray(costs, dtype=float)[ok]
        + snapped["distance"].to_numpy()[ok] / snap_speed
    )
    starts = pd.Series(start, index=snapped["node"].to_numpy()[ok].astype(np.int64))
    return g.reach(starts, limit=limit)


class TestReachPoints:
    def test_is_snap_then_reach(self, grid):
        points = _points(30)
        costs = np.random.default_rng(2).uniform(0, 300, 30)
        res = grid.reach_points(
            points, costs=costs, limit=900, max_snap=60, snap_speed=1.1
        )
        ref = _manual_reach(grid, points, costs, 900, 60, 1.1)
        assert isinstance(res, gpd.GeoDataFrame)
        assert res.columns.tolist() == ["node", "cost", "geometry"]
        assert res["node"].tolist() == ref.index.tolist()
        assert np.allclose(res["cost"], ref)
        assert res.geometry.tolist() == grid.node_points.loc[ref.index].tolist()

    def test_costs_column_and_no_snap_cost(self, chain):
        points = gpd.GeoDataFrame(
            {"c": [5.0, 0.0]}, geometry=[Point(0, 30), Point(300, 0)], crs=CRS
        )
        res = chain.reach_points(points, costs="c")
        assert res.set_index("node")["cost"].to_dict() == {
            0: 5.0,
            1: 15.0,
            2: 30.0,
            3: 0.0,
        }

    def test_groups(self, chain):
        points = gpd.GeoDataFrame(
            {"origin": ["b", "a", "b"]},
            geometry=[Point(0, 0), Point(300, 0), Point(5000, 0)],
            crs=CRS,
        )
        res = chain.reach_points(points, group="origin", limit=20, max_snap=100)
        assert res.columns.tolist() == ["origin", "node", "cost", "geometry"]
        assert list(zip(res["origin"], res["node"], res["cost"], strict=True)) == [
            ("b", 0, 0.0),
            ("b", 1, 10.0),
            ("a", 3, 0.0),
        ]

    def test_group_array(self, chain):
        points = gpd.GeoSeries([Point(0, 0), Point(300, 0)], crs=CRS)
        res = chain.reach_points(points, group=np.array([1, 2]), limit=0)
        assert res.columns.tolist() == ["group", "node", "cost", "geometry"]
        assert res["group"].tolist() == [1, 2]

    def test_no_point_snapped(self, chain):
        points = gpd.GeoSeries([Point(0, 1000)], crs=CRS)
        res = chain.reach_points(points, max_snap=10)
        assert len(res) == 0
        assert res.columns.tolist() == ["node", "cost", "geometry"]

    def test_invalid_snap_speed(self, chain):
        with pytest.raises(ValueError, match="snap_speed"):
            chain.reach_points(gpd.GeoSeries([Point(0, 0)], crs=CRS), snap_speed=0)


class TestPointReachTable:
    def test_combine_is_reach_points(self, grid):
        points = _points(60)
        table = grid.points_reach_table(points, 900, max_snap=60, snap_speed=1.1)
        assert isinstance(table, PointReachTable)
        rng = np.random.default_rng(5)
        labels = rng.choice(points.index, 40)
        costs = rng.uniform(0, 300, 40)
        res = table.combine(labels, costs=costs, limit=900)
        sub = gpd.GeoSeries(points.loc[labels].to_numpy(), crs=CRS)
        ref = grid.reach_points(
            sub, costs=costs, limit=900, max_snap=60, snap_speed=1.1
        )
        assert res.index.tolist() == ref["node"].tolist()
        assert np.allclose(res, ref["cost"], rtol=1e-6, atol=0)

    def test_cap_includes_snap(self, chain):
        """EgressTable: snap plus road cost within cap."""
        points = gpd.GeoSeries([Point(0, 10)], index=["a"], crs=CRS)
        table = chain.points_reach_table(points, 100, snap_speed=1.0)
        res = table.combine(["a"], costs=[100.0], cap=40)
        assert res.to_dict() == {0: 110.0, 1: 120.0, 2: 140.0}
        res = table.combine(["a"], costs=[100.0], cap=39)
        assert res.to_dict() == {0: 110.0, 1: 120.0}

    def test_groups_and_unknown_labels(self, chain):
        points = gpd.GeoSeries(
            [Point(0, 0), Point(300, 0), Point(0, 5000)],
            index=["a", "b", "far"],
            crs=CRS,
        )
        table = chain.points_reach_table(points, 30, max_snap=100)
        assert table.point_node.tolist()[2] == -1
        res = table.combine(
            ["a", "b", "zz", "far", "a"],
            costs=[0.0, 5.0, 0.0, 0.0, 1.0],
            group=pd.Series(["x", "x", "x", "y", "y"], name="origin"),
        )
        assert res.index.names == ["origin", "node"]
        assert res.to_dict() == {
            ("x", 0): 0.0,
            ("x", 1): 10.0,
            ("x", 2): 30.0,
            ("x", 3): 5.0,
            ("y", 0): 1.0,
            ("y", 1): 11.0,
            ("y", 2): 31.0,
        }

    def test_snap_above_limit(self, chain):
        points = gpd.GeoSeries([Point(0, 50)], index=["a"], crs=CRS)
        table = chain.points_reach_table(points, 40, snap_speed=1.0)
        assert table.point_node.tolist() == [-1]
        assert len(table.combine(["a"])) == 0

    def test_errors(self, chain):
        points = gpd.GeoSeries([Point(0, 0), Point(0, 0)], index=["a", "a"], crs=CRS)
        with pytest.raises(ValueError, match="unique"):
            chain.points_reach_table(points, 10)
        table = chain.points_reach_table(points.iloc[:1], 10)
        with pytest.raises(ValueError, match="cap"):
            table.combine(["a"], cap=11)
        with pytest.raises(ValueError, match="Costs"):
            table.combine(["a"], costs=[-1.0])
        with pytest.raises(ValueError, match="one value per row"):
            table.combine(["a"], costs=[1.0, 2.0])

    def test_attributes(self, grid):
        table = grid.points_reach_table(_points(10), 300, max_snap=60)
        assert len(table) == 10
        assert table.limit == 300
        assert table.nbytes == (
            table.table.nbytes + table.point_node.nbytes + table.point_snap.nbytes
        )
        assert "10 points" in repr(table)


class TestReachPointsFrom:
    """One-way chain 0 -> 1 -> 2 -> 3, times 10, 20, 30"""

    @pytest.fixture
    def one_way(self):
        lines = _chain_lines(t=[10.0, 20.0, 30.0])
        return GeoPandasGraph.from_lines(lines, weights="t", directed=True)

    def test_reach_points(self, one_way):
        stops = gpd.GeoSeries([Point(300, 0)], crs=CRS)
        res = one_way.reach_points(stops, direction="from")
        assert dict(zip(res["node"], res["cost"], strict=True)) == {
            0: 60.0,
            1: 50.0,
            2: 30.0,
            3: 0.0,
        }
        assert one_way.reach_points(stops)["node"].tolist() == [3]

    def test_points_reach_table(self, one_way):
        stops = gpd.GeoSeries(
            [Point(300, 0), Point(100, 0)], index=["s3", "s1"], crs=CRS
        )
        table = one_way.points_reach_table(stops, 100, direction="from")
        res = table.combine(["s3", "s1"], costs=[0.0, 5.0], limit=100)
        expected = one_way.reach_points(
            stops, costs=[0.0, 5.0], limit=100, direction="from"
        )
        # 0 reaches s1 (at node 1) in 10 + 5, 2 reaches only s3 in 30
        assert res.to_dict() == {0: 15.0, 1: 5.0, 2: 30.0, 3: 0.0}
        assert res.to_dict() == dict(
            zip(expected["node"], expected["cost"], strict=True)
        )


# -------------------------------------------------------------------------------------
# Aggregate from points


def _value_points() -> gpd.GeoDataFrame:
    """Near node 0, near node 3, and one far from any node"""
    return gpd.GeoDataFrame(
        {"a": [1.0, 10.0, 100.0], "b": [2.0, np.nan, 200.0]},
        geometry=[Point(5, 0), Point(295, 0), Point(150, 500)],
        crs=CRS,
    )


class TestAggregatePoints:
    def test_sum(self, chain):
        with pytest.warns(UserWarning, match="1 points further than max_snap") as rec:
            res = chain.aggregate_points(_value_points(), "a", 30, max_snap=50)
        # at the caller, not in pandasgraph
        assert rec[0].filename == __file__
        assert isinstance(res, gpd.GeoDataFrame)
        assert list(res.columns) == ["node", "a", "geometry"]
        # 0 -(10)- 1 -(20)- 2 -(30)- 3: node 2 reaches 0 and 3 at 30
        assert dict(zip(res["node"], res["a"], strict=True)) == {
            0: 1.0,
            1: 1.0,
            2: 11.0,
            3: 10.0,
        }
        assert res.geometry.x.tolist() == [0.0, 100.0, 200.0, 300.0]

    def test_columns_and_distances(self, chain):
        points = _value_points().iloc[:2]
        res = chain.aggregate_points(points, ["a", "b"], [10, 30], agg="count")
        assert list(res.columns) == ["node", "a_10", "a_30", "b_10", "b_30", "geometry"]
        row = res.set_index("node").loc[2]
        assert (row["a_10"], row["a_30"], row["b_10"], row["b_30"]) == (0, 2, 0, 1)

    def test_invalid(self, chain):
        with pytest.raises(TypeError):
            chain.aggregate_points(_value_points().geometry, "a", 30)
        with pytest.raises(ValueError, match="missing"):
            chain.aggregate_points(_value_points(), ["a", "missing"], 30)


# -------------------------------------------------------------------------------------
# Optional geo dependencies


def _run(code: str) -> str:
    res = subprocess.run(
        [sys.executable, "-c", code], capture_output=True, text=True, check=True
    )
    return res.stdout.strip()


class TestOptionalImport:
    def test_import_without_geopandas(self):
        """Importing pandasgraph does not import geopandas, shapely or pandana."""
        out = _run(
            "import sys, pandasgraph\n"
            "print(sorted(m for m in ('geopandas', 'shapely', 'pandana') "
            "if m in sys.modules))"
        )
        assert out == "[]"

    def test_geo_names_need_geopandas(self):
        out = _run(
            "import sys\n"
            "sys.modules['geopandas'] = None\n"
            "import pandasgraph as pg\n"
            "pg.PandasGraph\n"
            "try:\n"
            "    pg.GeoPandasGraph\n"
            "except ImportError as error:\n"
            "    print(error)"
        )
        assert "needs geopandas and shapely" in out

    def test_unknown_attribute(self):
        import pandasgraph

        with pytest.raises(AttributeError, match="no attribute 'missing'"):
            pandasgraph.missing  # noqa: B018


# -------------------------------------------------------------------------------------
# Text node ids


class TestTextIds:
    @pytest.fixture
    def graphs(self):
        lines = _grid_lines()
        text = lines.assign(
            **{col: "n" + lines[col].astype(str) for col in ("from", "to")}
        )
        return (
            GeoPandasGraph.from_lines(lines, weights="time"),
            GeoPandasGraph.from_lines(text, weights="time"),
        )

    def test_snap(self, graphs):
        ref, g = graphs
        points = _points(30)
        res, expected = (
            g.snap(points, max_distance=60),
            ref.snap(points, max_distance=60),
        )
        assert res["node"].isna().equals(expected["node"].isna())
        found = expected["node"].notna()
        assert res.loc[found, "node"].tolist() == [
            f"n{i}" for i in expected.loc[found, "node"]
        ]
        np.testing.assert_allclose(res["distance"], expected["distance"])

    def test_reach_points_and_table(self, graphs):
        ref, g = graphs
        points = _points(20)
        res = g.reach_points(points, limit=300, max_snap=80, snap_speed=1.0)
        expected = ref.reach_points(points, limit=300, max_snap=80, snap_speed=1.0)
        res = res.set_index("node").sort_index()
        expected = expected.set_index("node")
        expected.index = "n" + expected.index.astype(str)
        expected = expected.sort_index()
        np.testing.assert_allclose(res["cost"], expected["cost"])
        assert res.geometry.geom_equals(expected.geometry).all()

        table = g.points_reach_table(points, limit=300, max_snap=80, snap_speed=1.0)
        combined = table.combine(points.index).sort_index()
        np.testing.assert_allclose(combined.to_numpy(), res["cost"].to_numpy())


# -------------------------------------------------------------------------------------
# 0.x forms, removed in 1.0


class TestRemoved:
    def test_constructor_positional(self):
        points = gpd.GeoSeries([Point(0, 0), Point(1, 0)], index=[0, 1], crs=CRS)
        with pytest.raises(TypeError, match="positional"):
            GeoPandasGraph(pd.Series([0]), pd.Series([1]), points)

    def test_from_lines_positional(self):
        lines = _chain_lines(t=[10.0, 20.0, 30.0])
        with pytest.raises(TypeError, match="positional"):
            GeoPandasGraph.from_lines(lines, "from", "to", "t")

    def test_snap_positional(self, chain):
        points = gpd.GeoSeries([Point(0, 50)], crs=CRS)
        with pytest.raises(TypeError, match="positional"):
            chain.snap(points, 40)

    def test_reach_points_positional_costs(self, chain):
        points = gpd.GeoSeries([Point(0, 0)], crs=CRS)
        with pytest.raises(TypeError, match="positional"):
            chain.reach_points(points, [5.0], limit=20)

    def test_reverse(self):
        lines = _chain_lines(t=[10.0, 20.0, 30.0])
        one_way = GeoPandasGraph.from_lines(lines, weights="t", directed=True)
        stops = gpd.GeoSeries([Point(300, 0)], index=["s"], crs=CRS)
        with pytest.raises(TypeError, match="reverse"):
            one_way.reach_points(stops, reverse=True)
        with pytest.raises(TypeError, match="reverse"):
            one_way.points_reach_table(stops, 100, reverse=True)

    def test_invalid_direction(self, chain):
        stops = gpd.GeoSeries([Point(0, 0)], crs=CRS)
        with pytest.raises(ValueError, match="direction must be"):
            chain.reach_points(stops, direction="back")

    def test_combine_positional_costs(self, chain):
        points = gpd.GeoSeries([Point(0, 0)], index=["a"], crs=CRS)
        table = chain.points_reach_table(points, 100)
        with pytest.raises(TypeError, match="positional"):
            table.combine(["a"], [5.0], 20)


@pytest.mark.parametrize("unlimited", [None, np.inf])
def test_snap_without_maximum_distance(unlimited):
    lines = gpd.GeoDataFrame(
        {"from": [1], "to": [2]},
        geometry=[shapely.LineString([(0, 0), (10, 0)])],
        crs="EPSG:2154",
    )
    graph = GeoPandasGraph.from_lines(lines)
    points = gpd.GeoSeries([shapely.Point(0, 1000)], crs="EPSG:2154")

    assert graph.snap(points, max_distance=unlimited)["distance"].tolist() == [1000]
    assert graph.snap(points, max_distance=1)["distance"].isna().all()


def test_log_of_dropped_lines_and_far_points(caplog):
    lines = _chain_lines(t=[10.0, 20.0, np.nan])
    with caplog.at_level("INFO", logger="pandasgraph"):
        graph = GeoPandasGraph.from_lines(lines, weights="t", mask=[False, True, True])
        graph.snap(gpd.GeoSeries([Point(1e6, 1e6)], crs=graph.crs), max_distance=10)
    assert "1 lines of 3 out of the mask, 1 without an arc to travel" in caplog.text
    assert "1 points of 1 without node within 10" in caplog.text
    assert repr(graph) == "GeoPandasGraph(2 nodes, 1 arcs, undirected)"
