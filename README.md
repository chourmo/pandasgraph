# pandasgraph

Build a SciPy sparse graph from a pandas edge list, and run graph algorithms on it with results indexed by your own node ids.

Edges are given as pandas Series of source and target node ids, with optional weights and directions. `PandasGraph` turns them into a `scipy.sparse` matrix and maps node ids back in every result: degrees, connected components, shortest distances and shortest paths. Duplicated source-target pairs (multigraphs) are supported.

Documentation: <https://chourmo.github.io/pandasgraph/>

## Installation

The package is published on the `urbandev` channel of prefix.dev:

```bash
pixi add --channel https://prefix.dev/urbandev pandasgraph
```

pandasgraph needs Python 3.12 or later. The core needs pandas, numpy, scipy and pyarrow only: `import pandasgraph` does not import geopandas. `GeoPandasGraph` also needs geopandas and shapely, imported on first use. Add them to your environment (`pixi add geopandas`), or install the `geo` extra with pip (`pandasgraph[geo]`). `aggregate(..., engine="pandana")` needs pandana, AGPL-3.0: `pixi add pandana`, or the `pandana` extra with pip. The conda package does not install them, but constrains their versions. `ArcGraph.match` needs statisticshelpers, installed by the conda package; it is not on PyPI.

## Building a graph

Node ids can be integers of any size and sign, or text such as BDTopo identifiers, of any dtype (`int64`, `Int64`, `int64[pyarrow]`, `str`...), but not missing values. They do not need to be consecutive. Memory grows with the number of nodes, not with the largest id. Methods given a node id that is not in the graph raise a `ValueError`. Results sorted by node id need ids of a single type.

The other Series are matched to `sources` by index labels, in any order: they must have the same labels. Arrays and lists are matched by position.

```python
import pandas as pd
from pandasgraph import PandasGraph

edges = pd.DataFrame(
    {
        "source": [10, 20, 30, 30, 50],
        "target": [20, 30, 40, 50, 60],
        "length": [1.0, 2.0, 1.0, 5.0, 1.0],
    }
)

# Undirected and weighted
g = PandasGraph(edges["source"], edges["target"], weights=edges["length"])
```

The graph is **directed** when both `forward` and `backward` are given, or with `directed=True`, which makes every edge a one-way arc from source to target. `forward` and `backward` are boolean Series telling whether each edge can be travelled from source to target, and from target to source. Arguments after `sources` and `targets` are given by keyword. `reverse_weights` gives the weight in the backward direction; without it, an edge costs `weights` in both directions. Without `weights`, every edge costs 1. `forward` and `backward` are booleans, or integers read as booleans; missing values are `False`. Giving only one of them raises a `ValueError`. Weights of the arcs that can be travelled must be finite and non-negative: a `NaN`, an `inf` or a negative weight raises a `ValueError`, but a one-way edge may have any reverse weight.

```python
g = PandasGraph(
    edges["source"],
    edges["target"],
    forward=pd.Series([True] * 5),
    backward=pd.Series([False] * 5),
    weights=edges["length"],
    reverse_weights=edges["length"],
)
```

`PandasGraph.from_frame` builds a graph from a DataFrame of edges, one row per edge. Each argument is a column name, a Series with the index of the DataFrame, or an array; `source` and `target` default to the `"source"` and `"target"` columns, and `mask` keeps only some rows:

```python
g = PandasGraph.from_frame(edges, weights="length", mask=edges["length"] < 5)
g = PandasGraph.from_frame(edges, directed=True)
```

## Graph properties

```python
g.nodes                 # Index of node ids, named "node"
g.matrix                # scipy sparse array, indexed by internal node numbers
g.edges()               # DataFrame of source / target pairs, both directions if directed
g.degree()              # Series: number of edges per node
g.in_degree()           # directed graphs: also out_degree() and in_out_degree()
g.deadends()            # Index of the nodes with a single edge
g.components()          # Series: connected component id per node
g.component_deadends()  # Series: list of dead ends per component
```

## Shortest distances and paths

Pairs are a MultiIndex of node ids: sources on the first level, targets on the second, with any names.

```python
pairs = pd.MultiIndex.from_tuples([(10, 40), (10, 60)], names=["source", "target"])

g.shortest_distances(pairs)
#                cost
# source target
# 10     40       4.0
#        60       9.0

g.shortest_paths(pairs, limit=5)
#                cost           path
# source target
# 10     40       4.0  [10 20 30 40]
```

`limit` can be:

- `None` (default): no limit;
- a number: the same maximum cost for every pair;
- a Series of maximum costs, one per pair: with the index of the pairs, or indexed by unique pairs, in any order.

```python
g.shortest_paths(pairs, limit=pd.Series([3.0, 10.0], index=pairs))
#                cost              path
# source target
# 10     60       9.0  [10 20 30 50 60]
```

A limit also makes the search faster, as only the part of the graph within it is used, for a group of sources at once: with many sources, give pairs with close sources one after the other.

With a limit, pairs further apart than their maximum cost are dropped. Without a limit, a pair with no path gets an `inf` cost in `shortest_distances`, and is dropped from `shortest_paths`. A pair at cost 0 is kept by both.

Results keep the order of the pairs, one row per pair, duplicated pairs included. `path` is a pyarrow list of node ids (`list<int64>[pyarrow]` for integer ids, `list<string>[pyarrow]` for text), from source to target: `paths["path"].list.len()` gives the number of nodes, `paths.explode("path")` one row per node.

Dijkstra computes a row of costs to every node for each source. To bound memory, sources are computed by chunks, as many as fit in 256 MiB by default: `chunk_size` sets the number of sources per chunk, in `shortest_distances`, `shortest_paths` and `isochrones`.

## Isochrones

`isochrones` gives the cost from start nodes, a list, an array or an Index of node ids, to every node they reach. `limit` is `None`, a number, or a Series of maximum costs indexed by start ids. The result is a Series `cost` indexed by `start` and `node`, in the order of the starts.

```python
g.isochrones([10, 60], limit=pd.Series({10: 3.5, 60: 1.0}))
# start  node
# 10     10      0.0
#        20      1.0
#        30      3.0
# 60     50      1.0
#        60      0.0
# Name: cost, dtype: float64
```

## Reach from several starts

`reach` gives the lowest cost of every node reached from several starts at once: for each node, the lowest start cost plus distance from a start. Starts are a Series of start costs (finite, non-negative), indexed by node ids for one search, or by `(group, node)` ids for one search per group. `limit` is the maximum cost of a node, start cost included. A start repeated in a search keeps its lowest cost.

```python
starts = pd.Series([0.0, 2.0], index=pd.Index([10, 60], name="node"))

g.reach(starts, limit=4)
# node
# 10    0.0
# 20    1.0
# 30    3.0
# 40    4.0
# 50    3.0
# 60    2.0
# Name: cost, dtype: float64
```

Each search is a single Dijkstra from a virtual source linked to its starts. Results are ordered by group, in order of first appearance, then by node id. `chunk_size` sets the number of groups computed at once.

`direction` sets the direction of the costs: `"to"` (default) from the starts to each node, `"from"` from each node to the starts: on a directed graph, the time to the nearest equipment of each group, one-way streets included. Both are the same on an undirected graph. `reach_table`, `reach_k`, `reach_points` and `points_reach_table` take it too. `aggregate` has the same argument, seen from the node that aggregates, with `"from"` as default.

```python
equipments = pd.Series(0.0, index=pd.MultiIndex.from_arrays(
    [["school", "school", "pharmacy"], [20, 50, 40]], names=["type", "node"]))
g.reach(equipments, limit=900, direction="from")   # (type, node) -> time to the nearest
```

When the same starts are used many times with different costs, `reach_table` computes the distances from each start once, up to a limit, and `combine` adds the start costs without a new search:

```python
table = g.reach_table([10, 60], limit=10)
table.combine(starts, limit=4)            # same result as g.reach(starts, limit=4)
table.combine(starts, limit=4, cap=1.5)   # at most 1.5 from each start
table.to_series()                         # (start, node) -> cost
table.nbytes                              # memory of the table
```

`combine` gives the result of `reach` when `limit` is at most the table limit, up to the rounding of costs stored as float32. `cap` bounds the cost from each start; above the table limit it raises a `ValueError`, and so does a start that is not in the table.

## Nearest starts

`reach_k` gives the `k` nearest starts of every node and their costs, as pandana `nearest_pois`: the 3 nearest pharmacies, the nearest school of each type... Starts are given as in `reach`, a Series of start costs indexed by node ids, or by `(group, node)` ids for the nearest starts of each group. With `direction="from"`, costs are from each node to the starts, the usual case for the time to the nearest equipment on a directed graph.

```python
equipments = pd.Series(0.0, index=pd.MultiIndex.from_arrays(
    [["school", "school", "pharmacy"], [20, 50, 40]], names=["type", "node"]))

g.reach_k(equipments, k=2, limit=9, direction="from")
#                   start  cost
# type   node rank
# school 10   1        20   1.0
#             2        50   8.0
#        20   1        20   0.0
#             2        50   7.0
# ...
```

The result is indexed by `[group,] node, rank`, with the node id of each start and its cost; ties are ranked by start id, and a node with fewer than `k` starts within `limit` has fewer rows. `k=1` runs a single Dijkstra per group, the same cost as `reach` with the nearest start in addition; `k > 1` runs one Dijkstra per start, by chunks (`chunk_size`): with many starts and a large `limit`, the multithreaded pandana engine can be faster.

`engine="pandana"` uses pandana `nearest_pois` (optional dependency, AGPL-3.0). It needs a finite `limit` and start costs of 0, and truncates each arc weight to 0.001; `precompute` and `memory` work as in `aggregate`.

## Aggregating values within a distance

`aggregate` gives, for every node, an aggregation of the values of the nodes within a distance, included: jobs reachable in 30 minutes, shops within 500 m... Values are a Series or a DataFrame indexed by node ids; several rows may have the same node, and `NaN` are ignored.

```python
jobs = pd.Series([120.0, 35.0], index=[30, 50], name="jobs")

g.aggregate(jobs, 4)                                 # Series, one value per node
g.aggregate(jobs, [2, 4])                            # one column per distance
g.aggregate(jobs, 4, agg="mean", decay="linear")
g.aggregate(jobs, 4, direction="to")                 # values that reach each node
```

- `agg` is `"sum"`, `"count"`, `"mean"`, `"min"` or `"max"`. Nodes without any value get 0 for sum and count, `NaN` for the others.
- `decay` weights a value at distance d within a radius D, for sum and mean only: `"flat"` (1), `"linear"` (1 - d / D) or `"exp"` (exp(-d / D), alias `"exponential"`). As in pandana, mean is the mean of the weighted values.
- `direction="from"` (default) aggregates the values reached from each node, `"to"` the values that reach it. They are the same on an undirected graph.
- A list of distances is computed at once. A DataFrame of values gives one column per value column, or per (column, distance).

Two engines give the same results, up to rounding:

- `engine="scipy"` (default) runs one Dijkstra from each node with values, by chunks (`chunk_size`). It is exact, and its time grows with the number of nodes with values.
- `engine="pandana"` uses [pandana](https://github.com/UDST/pandana), an optional dependency under the AGPL-3.0 license (`pip install pandasgraph[pandana]`). It is multithreaded, and faster with many nodes with values or short distances. pandana truncates each arc weight to 0.001 and stores values as float32, so use units such as seconds or meters; arcs of weight 0 count 0.001.

With pandana, `precompute` caches, for every node, the nodes within a distance, which speeds up aggregations up to that distance. Its memory grows quickly with the distance, so by default (`precompute=None`) the largest distance that fits in `memory` is estimated from a sample of nodes, at most the aggregation distance. `memory` is a fraction of the total memory (default 0.1) or a number of bytes; `precompute=False` does not precompute, a number sets the distance.

```python
g.aggregate(jobs, 1800, engine="pandana")                     # precompute estimated
g.aggregate(jobs, 1800, engine="pandana", precompute=False)
g.aggregate(jobs, 900, engine="pandana", memory=2**31)       # 2 GiB budget
```

## Graphs with node coordinates

`GeoPandasGraph` is a `PandasGraph` whose nodes have points, in a projected CRS: a geographic CRS raises a `ValueError`, as snap distances and speeds need meters. `from_lines` builds one from a GeoDataFrame of LineStrings, one row per edge. Each argument is a column name, a Series with the index of the lines, or an array.

```python
from pandasgraph import GeoPandasGraph

g = GeoPandasGraph.from_lines(roads, "from", "to", weights="time")
g = GeoPandasGraph.from_lines(roads, weights="time", directed=True)  # one-way lines
g = GeoPandasGraph.from_lines(roads, None, None, tolerance=0.5)      # ids by topology

# from node ids, and a GeoSeries of points indexed by node id
g = GeoPandasGraph(sources, targets, node_points=points, weights=times)
```

A node's point is the first or last point of the first line that has it, sources first. Arcs with a `NaN` or infinite weight are dropped, and so are lines left without any arc, so points are only snapped to nodes that lead somewhere. `directed=True` makes each line a one-way arc from source to target; otherwise `forward` and `backward` work as in `PandasGraph`. `mask` keeps only some lines.

```python
g.node_points                       # GeoSeries of node points
g.snap(stops, max_distance=400)     # nearest node and distance of each point
g.to_geodataframe(g.reach(starts))  # results with their node points
```

`reach_points` snaps points to their nearest node, then runs `reach`. A point starts at its cost, plus its distance to its node divided by `snap_speed` if given. Points further than `max_snap` from any node are ignored, and `group` gives one search per group:

```python
g.reach_points(stops, costs="time", limit=1800, max_snap=400, snap_speed=1.1)
#    node   cost  geometry
g.reach_points(stops, costs="time", limit=1800, group="origin")
#    origin  node   cost  geometry
```

`points_reach_table` computes once the costs from each point, snap included, up to a limit. `combine(labels, costs=..., limit=..., cap=..., group=...)` then adds point costs without a new search. `cap` bounds the cost from each point, snap included. Labels that are not in the table are ignored, and so are points without a node.

```python
table = g.points_reach_table(stops, 900, max_snap=400, snap_speed=1.1)
table.combine(["s1", "s2"], costs=[120.0, 300.0], limit=1800, cap=600)
```

`aggregate_points` snaps points to their nearest node, then runs `aggregate` on some of their columns. Points further than `max_snap` from any node are ignored, with a warning. With a list of distances, columns are named `{column}_{distance}`:

```python
g.aggregate_points(firms, "jobs", 1800, max_snap=100)
#    node   jobs  geometry
g.aggregate_points(firms, ["jobs", "firms"], [900, 1800], engine="pandana")
#    node   jobs_900  jobs_1800  firms_900  firms_1800  geometry
```

## Building a topology from lines

`topology` gives source and target node ids to a GeoSeries of LineStrings, from their first and last points. Points within `tolerance` of each other share the same node, and so do points joined by a chain of such points. `tolerance` is in the units of the coordinates: project lines in a geographic CRS first, `topology` warns otherwise. Geometries other than LineStrings raise a `TypeError`, empty LineStrings a `ValueError`.

```python
import geopandas as gpd
from shapely.geometry import LineString
from pandasgraph import PandasGraph, topology

lines = gpd.GeoSeries(
    [
        LineString([(0, 0), (1, 0)]),
        LineString([(1, 0.05), (2, 0)]),
        LineString([(2, 0), (2, 1)]),
    ]
)
sources, targets = topology(lines, tolerance=0.1)  # [0, 1, 2], [1, 2, 3]
g = PandasGraph(sources, targets, weights=lines.length)
```

## Matching sequences to arcs

`ArcGraph` finds the arcs followed by a sequence: a trace, or a bus line known by its stops only. Its nodes are the directed arcs, so that a turn can have a cost, or be forbidden. The candidates of each step are given as a table, for example the arcs close to each point: no geometry is needed.

```python
import pandas as pd
from pandasgraph import ArcGraph, arc_links, route_parts

# a street 1-2, both ways, then a street from 2 to 3
arcs = pd.DataFrame(
    {"edge": [0, 0, 1], "source": [1, 2, 2], "target": [2, 1, 3], "time": [10, 10, 5]},
    index=["a", "a back", "b"],
)
links = arc_links(arcs["source"], arcs["target"])
edge = arcs["edge"]
u_turn = links["arc"].map(edge) == links["next"].map(edge)
g = ArcGraph(arcs["time"], links.assign(penalty=u_turn * 120))

# the first stop is close to both ways of the street
candidates = pd.DataFrame(
    {
        "sequence": 0,
        "step": [0, 0, 1],
        "arc": ["a", "a back", "b"],
        "position": [0.5, 0.5, 1.0],
        "cost": [2.0, 1.0, 0.0],
    }
)
moves = pd.DataFrame(
    {"limit": [300]}, index=pd.MultiIndex.from_tuples([(0, 1)])
)
matched = g.match(candidates, moves)
matched["arc"].tolist()   # ['a', 'b']
matched["route"].iloc[1]  # 10.0
route_parts(matched)      # the part of each arc followed
```

`match` chooses one candidate by step, at the lowest total cost of the candidates and of the routes between them (hidden Markov model, Viterbi algorithm). For the points of a trace, give the distance along the trace as `expected`: a move then costs the difference between its route and this distance.

If the candidates and the costs need a graph of their own for each sequence, build the links of these graphs in one table, with different nodes for each sequence: `lowest_cost_ways(links, ends)` finds the way of lowest cost of all of them in one search.

## Other helpers

These functions take a DataFrame of edges and its source and target columns. They build an undirected graph of the edges, or use the one given as `graph=`.

- `components(df, "source", "target")`: component id of each edge.
- `undirected_degrees(df, "source", "target")`: degrees of the source and target node of each edge, aligned on `df`.
- `is_deadend(df, "source", "target")`: boolean mask of edges touching a dead end.
- `filter_components(df, "source", "target", min_size=...)`: keep the edges of the components with at least `min_size` nodes. With the default `min_size=None`, keep the largest component only.
- `merge_chains(df, "source", "target")`: group edges forming chains without branches, joined at nodes of degree 2. For each edge, returns the chain `id`, its position `pos` in the chain, and `reversed`, true when the edge must be reversed to follow the chain. Chains start at a branch: an isolated path without any branch is not merged.
- `NodeEdges(df, "source", "target")`: table of the edges that meet each node, computed once. `edges(nodes)` gives the edges of nodes and the node at their other end, `around(nodes, steps, through=..., ends=...)` the mask of the edges within a number of edges, for example up to the next junctions, and `degree()` the number of edges of each node.
- `split_edges(df, "source", "target", "length", cuts)`: the reverse, parts of the edges cut at positions along them, with a new node at each cut. For each part, returns its edge, its position `pos` in it, its `start` and `end` along it, and its source and target. Cut the geometry of the lines with `start` and `end`.

## Versioning and upgrading from 0.x

From 1.0, pandasgraph follows semantic versioning: a 1.x version does not break the API. A name or argument to be removed is first deprecated with a `PandasGraphDeprecationWarning`, a `DeprecationWarning`, and removed in the next major version. To find deprecated forms in your code, turn the warning into an error in your tests, for example with pytest:

```toml
[tool.pytest.ini_options]
filterwarnings = ["error::pandasgraph.PandasGraphDeprecationWarning"]
```

pandasgraph 1.0 removes the 0.x forms deprecated in 0.16. To upgrade from 0.15 or earlier, first upgrade to 0.16 with the filter above, replace what fails, then upgrade to 1.0. See [CHANGELOG.md](CHANGELOG.md) for each change and its replacement.

## Development

```bash
pixi run test                    # tests, and the examples of the docstrings
pixi run -e oldest python -m pytest   # with the oldest supported versions
pixi run lint                    # ruff check, `pixi run format` to format
pixi run -e docs docs            # documentation, in docs/_build/html
```

Docstrings follow the [numpydoc](https://numpydoc.readthedocs.io/en/latest/format.html) format; the documentation build checks their parameters. The package ships type hints (`py.typed`).

## License

MIT. The optional pandana dependency is licensed under the AGPL-3.0.
