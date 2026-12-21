# Changelog

## 0.16.1

### Fixed

- Warnings point at the code calling pandasgraph: the warnings of `aggregate_points` (points too far from any node), of the pandana engine (arc weights below 1) and of `topology` (geographic CRS) pointed inside pandasgraph when called through a decorated method or another function.

## 0.16.0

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

## 0.15.0

- Node ids of any type: integers of any size and sign, floats, text. A dense lookup table is only used for small non-negative integer ids.
- Multigraph dummy nodes are never visible in results.

## 0.14.0

- Negative weights raise a `ValueError` (an undirected negative edge made scipy loop forever).
- Giving only one of `forward` and `backward` raises a `ValueError`; integer directions are read as booleans, missing values as `False`.
- Series are matched to `sources` by index label, arrays by position.
- Clear errors for empty graphs and unknown node ids.
