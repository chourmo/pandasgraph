# Changelog

## 1.6.0 (2027-01-02)

### Added

- `lowest_cost_ways`, the links of the way of lowest cost from each source to its own target, when each way has its own graph: one search finds all the ways, whatever their number.

### Fixed

- `shortest_distances` and `shortest_paths` with a limit per pair, and `ArcGraph.match`, failed if the limits were almost equal, different by a rounding error only.

## 1.5.0 (2027-01-02)

### Added

- A log, with the `pandasgraph` logger: what `filter_components` and `GeoPandasGraph.from_lines` drop, the nodes joined by `topology`, the chains of `merge_chains`, and the points without a node near them. Nothing is shown by default; `with pandasgraph.report("report.log"):` writes it to a file.
- `len(graph)` is the number of nodes of a `PandasGraph` or a `GeoPandasGraph`, `node in graph` tells if it has a node, and its display gives its nodes, its arcs and if it is directed.

### Fixed

- `merge_chains` cuts a chain longer than `max_length` in parts of `max_length` edges. The end of the chain could be left as single edges, and the parts had one edge more than `max_length`.

## 1.4.0 (2027-01-02)

### Added

- `ArcGraph`, a graph that goes from arc to arc, with a cost for the turns. Its method `match` finds the arcs followed by many sequences at once (points of a trace, stops of a line) from a table of candidates, without geometry. `arc_links` gives the arcs that follow each other, and `route_parts` the part of each arc followed.

### Changed

- The conda package needs statisticshelpers, used by `ArcGraph.match` only. `import pandasgraph` works without it.
- pandas 3.0.5 or later, the lower bound of statisticshelpers.

## 1.3.1 (2027-01-02)

### Changed

- `shortest_distances` and `shortest_paths` with a `limit` search each group of sources in the part of the graph within the limit only: faster with many sources on a large graph, and less memory. Same results. The searches are the shortest when pairs with close sources follow each other.

## 1.3.0 (2026-12-31)

### Added

- `NodeEdges`, the table of the edges that meet each node, to go through a network from edge to edge: `degree()`, `edges(nodes)` for the edges of nodes with the node at their other end, and `around(nodes, steps)` for the mask of the edges within a number of edges, with the nodes where the search goes on (`through`) and the edges reached by one end or by both (`ends`). Edges are given by their position; `PandasGraph` gives nodes only.

## 1.2.0 (2026-12-29)

### Added

- `split_edges` gives the parts of edges cut at positions along them, the reverse of `merge_chains`: the source and target of each part, with a new node at each cut, and its start and end along its edge. The nodes are given, of any type, or numbered after the largest integer id.

## 1.1.2 (2026-12-28)

### Changed

- No numpy type in the public signatures. The maximum distances `max_distance` of `GeoPandasGraph.snap` and `max_snap` of `reach_points`, `points_reach_table`, `aggregate_points` and `PointReachTable` are None by default, for no maximum; `numpy.inf` still works. Parameters that take values by position are typed as array-like: lists, tuples and arrays are accepted as before.

## 1.1.1 (2026-12-25)

### Fixed

- `directed_chains` numbers the chains in the order of their first edge (the edge at position 0), as documented: they were numbered by the smallest row of any of their edges, which differs when a chain starts after one of its own edges in the order of the rows.

## 1.1.0 (2026-12-25)

### Added

- `directed_chains` groups directed edges into chains through the nodes with exactly one edge in and one edge out, in the direction of the edges (for example one way streets in the direction of traffic), optionally with key columns that must stay equal and breaks given by the caller; each edge gets the id of its chain and its position along it. A cycle without other edges in or out becomes one chain. Unlike `merge_chains`, the direction is kept and chains have no maximum length.
- `node_groups` gives the groups of nodes joined by pairs: the representative (smallest id) of the group of each node.
- `PandasGraph.components` and `components` take `connection="strong"` for the strongly connected components of a directed graph; `"weak"` stays the default.

## 1.0.2 (2026-12-23)

### Fixed

- `merge_chains` merges a chain of two edges from a branch to a dead end (branch, node of degree 2, node of degree 1): each edge stayed alone, while longer chains to a dead end were merged. On the streets of a French region (BD TOPO, R93), 14,614 nodes of degree 2 were left between two edges for this reason.

## 1.0.1 (2026-12-22)

### Performance

- `topology` finds the identical points with a hash table (`pandas.factorize`) instead of sorting them with `numpy.unique(axis=0)`: about 3 times faster on 1.1 million lines, with the same node ids.

## 1.0.0 (2026-12-21)

pandasgraph 1.0 follows semantic versioning: a 1.x version does not break the API, and a name or argument is deprecated with a `PandasGraphDeprecationWarning` before its removal in the next major version.

### Removed

The 0.x forms deprecated in 0.16 are removed: see the table of 0.16.0 for their replacement. They now fail:

- optional arguments given by position raise a `TypeError` (`takes ... positional arguments`);
- `reverse=` raises a `TypeError` (`unexpected keyword argument`), and so does `comp_size=` in `filter_components`;
- `graph_with_mask`, `MergeIds`, `pandasgraph.szudzik_pairing`, `PandasGraph.G`, `PandasGraph.component_border_nodes` and `ReachTable.reverse` raise an `AttributeError`; `szudzik_pairing` stays in `pandasgraph.topology`, outside the public API;
- `limit=False` and `limit=True` raise a `ValueError` (`limit must be None or a non-negative number`);
- pairs given as a Series in `shortest_distances` and `shortest_paths` raise a `TypeError` (`pairs must be a MultiIndex`);
- starts given as a Series in `isochrones` raise a `TypeError`, instead of being read as node ids: the values of a 0.x Series of start costs could be taken for ids;
- `is_deadend(sources, targets, graph)` raises a `TypeError`.

`PandasGraphDeprecationWarning` is kept, for the deprecations of 1.x versions.

### Changed

- Python 3.12 or later: numpy 2.5 and scipy 1.18, the lower bounds of the dependencies, already needed it.
- Docstrings follow the numpydoc format, with a generated documentation (`pixi run -e docs docs`).
- The package ships type hints (`py.typed`).
- The CI tests Linux, macOS and Windows, with the latest versions and with the oldest supported ones (Python 3.12 and the lower bounds of the dependencies), and builds the documentation.
- The examples of the docstrings are tested.

## 0.16.1 (2026-12-21)

### Fixed

- Warnings point at the code calling pandasgraph: the warnings of `aggregate_points` (points too far from any node), of the pandana engine (arc weights below 1) and of `topology` (geographic CRS) pointed inside pandasgraph when called through a decorated method or another function.

## 0.16.0 (2026-12-21)

0.16 introduces the API of pandasgraph 1.0. The 0.x forms still work, with a `PandasGraphDeprecationWarning` (a `DeprecationWarning`, exported by `pandasgraph`); 1.0 removes them. To find them in your code, turn the warning into an error in your tests:

```toml
[tool.pytest.ini_options]
filterwarnings = ["error::pandasgraph.PandasGraphDeprecationWarning"]
```

### Deprecated, and their replacement

| 0.15 | 0.16 and 1.0 |
|---|---|
| optional arguments given by position | by keyword, after the main arguments (see below) |
| `graph_with_mask(df, "s", "t", "fwd", "bwd", weights="w", mask=m)` | `PandasGraph.from_frame(df, "s", "t", forward="fwd", backward="bwd", weights="w", mask=m)` |
| `g.G` | `g.matrix` |
| `g.shortest_distances(pairs_series)`, `g.shortest_paths(pairs_series)` | `g.shortest_distances(pairs_series.index)`: pairs are a MultiIndex; the column `distance` becomes `cost`, `base_distance` is dropped |
| `g.shortest_paths(pairs_series, limit=True)` | `g.shortest_paths(pairs_series.index, limit=pairs_series)`: the maxima are a Series given as `limit` |
| `g.isochrones(starts_series, limit=...)` | `g.isochrones(starts_series.index, limit=...)`: starts are node ids; the result index is `start` / `node` instead of `source` / `target`, and the Series is named `cost` |
| `g.isochrones(starts_series, limit=True)` | `g.isochrones(starts_series.index, limit=starts_series)` |
| `limit=False` | `limit=None` (the default) |
| `reverse=True` / `reverse=False` | `direction="from"` / `direction="to"` (the default), in `reach`, `reach_table`, `reach_k`, `ReachTable`, `reach_points`, `points_reach_table` and `PointReachTable` |
| `ReachTable.reverse` | `ReachTable.direction` |
| `g.component_border_nodes()`: DataFrame `node_id` indexed by `comp_id` | `g.component_deadends()`: Series `node` of lists indexed by `component` |
| `MergeIds(df, "s", "t").ids(dropna=..., max_length=...)` | `merge_chains(df, "s", "t", dropna=..., max_length=...)` |
| `filter_components(df, "s", "t", comp_size=0)` | `filter_components(df, "s", "t")`: `min_size=None` keeps the largest component |
| `filter_components(df, "s", "t", comp_size=n)` | `filter_components(df, "s", "t", min_size=n)` |
| `is_deadend(sources, targets, graph)` | `is_deadend(df, "s", "t", graph=graph)` |
| `pandasgraph.szudzik_pairing` | leaves the public API |

Arguments now given by keyword (0.15 positional calls warn):

- `PandasGraph(sources, targets, *, forward, backward, weights, reverse_weights, directed)`
- `GeoPandasGraph(sources, targets, *, node_points, ...)` and `GeoPandasGraph.from_lines(lines, source, target, *, weights, ...)`
- `to_external(ids, *, guard)`, `edges(*, source_name, target_name)`
- `shortest_paths`, `shortest_distances`, `isochrones`, `reach`: `(…, *, limit, chunk_size)`; `reach_table(starts, limit, *, direction, chunk_size)`
- `reach_k(starts, *, k, limit, direction, ...)`, `aggregate(values, distance, *, agg, decay, direction, ...)`
- `ReachTable.combine(starts, *, limit, cap)`
- `snap(points, *, max_distance)`, `reach_points(points, *, costs, limit, ...)`, `PointReachTable.combine(labels, *, costs, limit, cap, group)`
- `components`, `filter_components`, `undirected_degrees`: `(df, source, target, *, graph, ...)`

### Added

- `PandasGraph.from_frame`: columns, Series or arrays, and a `mask`.
- `directed=True` in `PandasGraph` and `from_frame`: every edge is a one-way arc from source to target.
- `limit` as a Series of maxima, one per pair in `shortest_*` or per start in `isochrones`, in place of `limit=True`.
- `direction` in every reach method, and `PointReachTable.direction`.
- `component_deadends`, `merge_chains`, `PandasGraphDeprecationWarning`.
- `CHANGELOG.md`.

### Changed, without a deprecation period

- `g.nodes` is a `pd.Index` named `node`, not a Series indexed from 0: `.tolist()`, `.to_numpy()`, `.values`, `len` and `isin` work as before, `.iloc` does not.
- `g.deadends()` is a `pd.Index` named `node`, not a numpy array.
- The Series indexed by node, such as `degree()` and `components()`, have an index named `node`.

## 0.15.0 (2026-12-21)

- Node ids of any type: integers of any size and sign, floats, text. A dense lookup table is only used for small non-negative integer ids.
- Multigraph dummy nodes are never visible in results.

## 0.14.0 (2026-12-21)

- Negative weights raise a `ValueError` (an undirected negative edge made scipy loop forever).
- Giving only one of `forward` and `backward` raises a `ValueError`; integer directions are read as booleans, missing values as `False`.
- Series are matched to `sources` by index label, arrays by position.
- Clear errors for empty graphs and unknown node ids.
