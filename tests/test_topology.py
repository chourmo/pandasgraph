"""Tests for pandasgraph.topology module."""

import warnings

import geopandas as gpd
import numpy as np
import pandas as pd
import pytest
from shapely.geometry import LineString, MultiLineString, Point

from pandasgraph.topology import first_last_points, szudzik_pairing, topology


class TestSzudzikPairing:
    def test_returns_series(self):
        x = pd.Series([1.0, 2.0, 3.0])
        y = pd.Series([4.0, 5.0, 6.0])
        result = szudzik_pairing(x, y)
        assert isinstance(result, np.ndarray)

    def test_unique_pairs(self):
        """Different (x, y) pairs should produce different ids."""
        x = pd.Series([0.0, 1.0, 0.0])
        y = pd.Series([0.0, 0.0, 1.0])
        result = szudzik_pairing(x, y)
        assert len(set(result)) == 3

    def test_same_pairs_same_id(self):
        """Identical (x, y) should produce the same id."""
        x = pd.Series([1.0, 1.0])
        y = pd.Series([2.0, 2.0])
        result = szudzik_pairing(x, y)
        assert result[0] == result[1]

    def test_length_preserved(self):
        x = pd.Series([1.0, 2.0, 3.0, 4.0])
        y = pd.Series([5.0, 6.0, 7.0, 8.0])
        result = szudzik_pairing(x, y)
        assert len(result) == 4


class TestFirstLastPoints:
    def test_two_point_line(self):
        line = gpd.GeoSeries([LineString([(0, 0), (1, 1)])])
        result = first_last_points(line)
        assert len(result) == 2

    def test_multipoint_line_returns_endpoints(self):
        """A line with interior points should still return only 2 endpoints."""
        line = gpd.GeoSeries([LineString([(0, 0), (0.5, 0.5), (1, 1)])])
        result = first_last_points(line)
        assert len(result) == 2

    def test_position_flag_adds_type_column(self):
        line = gpd.GeoSeries([LineString([(0, 0), (1, 1)])])
        result = first_last_points(line, position=True)
        assert "type" in result.columns

    def test_position_first_last_labels(self):
        lines = gpd.GeoSeries(
            [LineString([(0, 0), (1, 1)]), LineString([(2, 2), (3, 3)])]
        )
        result = first_last_points(lines, position=True)
        types = result["type"].tolist()
        assert types == ["first", "last", "first", "last"]


class TestTopology:
    def test_returns_two_series(self):
        lines = gpd.GeoSeries(
            [
                LineString([(0, 0), (1, 0)]),
                LineString([(1, 0), (2, 0)]),
            ]
        )
        sources, targets = topology(lines)
        assert isinstance(sources, pd.Series)
        assert isinstance(targets, pd.Series)

    def test_index_aligned_to_input(self):
        lines = gpd.GeoSeries(
            [
                LineString([(0, 0), (1, 0)]),
                LineString([(1, 0), (2, 0)]),
            ]
        )
        sources, targets = topology(lines)
        assert list(sources.index) == list(lines.index)
        assert list(targets.index) == list(lines.index)

    def test_shared_node_same_id(self):
        """Lines sharing an endpoint should have the same node id."""
        lines = gpd.GeoSeries(
            [
                LineString([(0, 0), (1, 0)]),
                LineString([(1, 0), (2, 0)]),
            ]
        )
        sources, targets = topology(lines)
        # Target of line 0 and source of line 1 should be the same node
        assert targets.iloc[0] == sources.iloc[1]

    def test_non_sharing_nodes_different_id(self):
        """Lines not sharing endpoints should have distinct node ids."""
        lines = gpd.GeoSeries(
            [
                LineString(
                    [(0, 0), (2, 0)]
                ),  # endpoints 2 units apart — no snapping at tolerance=1
                LineString([(100, 100), (200, 100)]),  # far away from first line
            ]
        )
        sources, targets = topology(lines)
        all_ids = set(sources.tolist() + targets.tolist())
        assert len(all_ids) == 4

    def test_snapping_within_tolerance(self):
        """Points within tolerance should be snapped to the same node."""
        lines = gpd.GeoSeries(
            [
                LineString([(0, 0), (1, 0)]),
                LineString([(1.001, 0), (2, 0)]),  # endpoint very close to (1,0)
            ]
        )
        sources, targets = topology(lines, tolerance=0.01)
        # After snapping, target of line 0 == source of line 1
        assert targets.iloc[0] == sources.iloc[1]

    def test_wrong_geometry_type_raises(self):
        pts = gpd.GeoSeries([Point(0, 0), Point(1, 1)])
        with pytest.raises(TypeError, match="LineStrings"):
            topology(pts)


class TestSzudzikCollisions:
    def test_no_collision_when_y_above_x(self):
        """Distinct points must keep distinct ids, also when y is always
        greater than x, as in projected French coordinates."""
        xs, ys = np.meshgrid(np.arange(0, 3, 0.1), np.arange(10, 13, 0.1))
        x = pd.Series(xs.ravel().round(1))
        y = pd.Series(ys.ravel().round(1))
        ids = szudzik_pairing(x, y)
        assert len(set(ids)) == len(x)


class TestFirstLastPointsIndex:
    def test_duplicated_index_labels(self):
        """Lines sharing an index label are not merged."""
        lines = gpd.GeoSeries(
            [
                LineString([(0, 0), (1, 0)]),
                LineString([(5, 5), (6, 5)]),
                LineString([(9, 9), (9, 8)]),
            ],
            index=[7, 7, 8],
        )
        result = first_last_points(lines)
        assert result["geomid"].tolist() == [7, 7, 7, 7, 8, 8]
        assert result[["x", "y"]].values.tolist() == [
            [0, 0],
            [1, 0],
            [5, 5],
            [6, 5],
            [9, 9],
            [9, 8],
        ]


class TestTopologySnapping:
    def test_readme_example(self):
        lines = gpd.GeoSeries(
            [
                LineString([(0, 0), (1, 0)]),
                LineString([(1, 0.05), (2, 0)]),
                LineString([(2, 0), (2, 1)]),
            ]
        )
        sources, targets = topology(lines, tolerance=0.1)
        assert sources.tolist() == [0, 1, 2]
        assert targets.tolist() == [1, 2, 3]

    def test_snapping_is_transitive(self):
        """0 and 1.6 are joined through 0.8: the three points share a node."""
        lines = gpd.GeoSeries(
            [
                LineString([(0, 0), (0, 10)]),
                LineString([(0.8, 0), (0.8, -10)]),
                LineString([(1.6, 0), (1.6, 10)]),
            ]
        )
        sources, targets = topology(lines, tolerance=1)
        assert sources.nunique() == 1
        assert targets.nunique() == 3

    def test_small_tolerance_keeps_close_points(self):
        """Points further apart than tolerance stay apart, however close."""
        lines = gpd.GeoSeries(
            [LineString([(0, 0), (1, 0)]), LineString([(1.04, 0), (2, 0)])]
        )
        sources, targets = topology(lines, tolerance=0.01)
        assert targets.iloc[0] != sources.iloc[1]

    def test_zero_tolerance_joins_identical_points(self):
        lines = gpd.GeoSeries(
            [LineString([(0, 0), (1, 0)]), LineString([(1, 0), (2, 0)])]
        )
        sources, targets = topology(lines, tolerance=0)
        assert targets.iloc[0] == sources.iloc[1]
        assert len(set(sources) | set(targets)) == 3

    def test_geographic_crs(self):
        """A 3 km line in degrees keeps two nodes, with a warning."""
        lines = gpd.GeoSeries([LineString([(5.40, 43.30), (5.43, 43.30)])], crs=4326)
        with pytest.warns(UserWarning, match="Geographic CRS") as record:
            sources, targets = topology(lines, tolerance=0.0001)
        assert record[0].filename == __file__
        assert sources.iloc[0] != targets.iloc[0]

    def test_projected_crs_no_warning(self):
        lines = gpd.GeoSeries([LineString([(0, 0), (1, 0)])], crs=2154)
        with warnings.catch_warnings():
            warnings.simplefilter("error")
            topology(lines)

    def test_duplicated_index_labels(self):
        lines = gpd.GeoSeries(
            [LineString([(0, 0), (1, 0)]), LineString([(1, 0), (2, 0)])],
            index=[3, 3],
        )
        sources, targets = topology(lines, tolerance=0.1)
        assert sources.tolist() == [0, 1]
        assert targets.tolist() == [1, 2]
        assert list(sources.index) == [3, 3]

    def test_empty(self):
        sources, targets = topology(gpd.GeoSeries([], dtype="geometry"))
        assert len(sources) == 0 and len(targets) == 0


class TestTopologyGeometryChecks:
    def test_multilinestring_after_linestring(self):
        lines = gpd.GeoSeries(
            [
                LineString([(0, 0), (1, 0)]),
                MultiLineString([[(5, 5), (6, 6)], [(7, 7), (8, 8)]]),
            ]
        )
        with pytest.raises(TypeError, match="MultiLineString"):
            topology(lines)

    def test_single_wrong_geometry(self):
        with pytest.raises(TypeError, match="Point"):
            topology(gpd.GeoSeries([Point(0, 0)]))

    def test_missing_geometry(self):
        with pytest.raises(TypeError, match="None"):
            topology(gpd.GeoSeries([LineString([(0, 0), (1, 0)]), None]))

    def test_empty_linestring(self):
        with pytest.raises(ValueError, match="empty"):
            topology(gpd.GeoSeries([LineString([(0, 0), (1, 0)]), LineString()]))
