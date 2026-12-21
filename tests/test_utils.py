"""Tests for pandasgraph.utils module."""

import numpy as np
import pandas as pd
import pytest
import scipy.sparse as ss

from pandasgraph.utils import csr_to_source_target


class TestCsrToSourceTarget:
    def test_simple_graph(self):
        # 0->1, 1->2, 2->0
        data = np.ones(3)
        row = np.array([0, 1, 2])
        col = np.array([1, 2, 0])
        csr = ss.csr_array((data, (row, col)), shape=(3, 3))
        source, target = csr_to_source_target(csr)
        np.testing.assert_array_equal(source, [0, 1, 2])
        np.testing.assert_array_equal(target, [1, 2, 0])

    def test_empty_graph(self):
        csr = ss.csr_array((3, 3))
        source, target = csr_to_source_target(csr)
        assert len(source) == 0
        assert len(target) == 0

    def test_invalid_input(self):
        with pytest.raises(TypeError):
            csr_to_source_target(np.eye(3))

    def test_dtype_int64(self):
        data = np.ones(2)
        row = np.array([0, 1])
        col = np.array([1, 0])
        csr = ss.csr_array((data, (row, col)), shape=(2, 2))
        source, target = csr_to_source_target(csr)
        assert source.dtype == np.int64
        assert target.dtype == np.int64


# -------------------------------------------------------------------------------------
# indicators.components


class TestComponentsFunction:
    def _edges(self):
        return pd.DataFrame({"source": [10, 20, 70], "target": [20, 30, 80]})

    def test_from_columns(self):
        from pandasgraph import components

        comp = components(self._edges(), "source", "target")
        assert comp.iloc[0] == comp.iloc[1] != comp.iloc[2]
        assert comp.index.equals(self._edges().index)

    def test_from_graph(self):
        from pandasgraph import PandasGraph, components

        df = self._edges()
        graph = PandasGraph(df["source"], df["target"])
        assert components(df, "source", None, graph=graph).equals(
            components(df, "source", "target")
        )

    def test_directed_graph_is_weakly_connected(self):
        from pandasgraph import PandasGraph, components

        df = self._edges()
        graph = PandasGraph(
            df["source"],
            df["target"],
            forward=pd.Series([True, False, True]),
            backward=pd.Series([False, True, False]),
        )
        comp = components(df, "source", None, graph=graph)
        assert comp.iloc[0] == comp.iloc[1] != comp.iloc[2]

    def test_missing_target(self):
        from pandasgraph import components

        with pytest.raises(ValueError, match="target is needed"):
            components(self._edges(), "source", None)
