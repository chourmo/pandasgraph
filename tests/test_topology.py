"""Tests for pandasgraph.topology module."""

import numpy as np
import pandas as pd
import geopandas as gpd
import pytest
from shapely.geometry import LineString

from pandasgraph.topology import szudzik_pairing, first_last_points, topology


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
        from shapely.geometry import Point

        pts = gpd.GeoSeries([Point(0, 0), Point(1, 1)])
        with pytest.raises(AttributeError):
            topology(pts)
