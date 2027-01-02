API reference
=============

.. currentmodule:: pandasgraph

Graphs
------

.. autoclass:: PandasGraph
   :members:

.. autoclass:: ReachTable
   :members:

Graphs with node coordinates
----------------------------

They need geopandas and shapely.

.. autoclass:: GeoPandasGraph
   :members:
   :show-inheritance:

.. autoclass:: PointReachTable
   :members:

Matching sequences to arcs
--------------------------

.. autoclass:: ArcGraph
   :members:

.. autofunction:: arc_links

.. autofunction:: route_parts

.. autofunction:: lowest_cost_ways

Topology
--------

.. autofunction:: topology

.. autofunction:: first_last_points

Log
---

.. autofunction:: report

Edge helpers
------------

.. autoclass:: NodeEdges
   :members:

.. autofunction:: components

.. autofunction:: filter_components

.. autofunction:: undirected_degrees

.. autofunction:: is_deadend

.. autofunction:: merge_chains

.. autofunction:: split_edges

.. autofunction:: directed_chains

.. autofunction:: node_groups

Warnings
--------

.. autoclass:: PandasGraphDeprecationWarning
