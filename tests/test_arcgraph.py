import itertools

import numpy as np
import pandas as pd
import pytest

from pandasgraph import ArcGraph, arc_links, route_parts


def street_arcs(edges):
    """Both ways of edges (a, b, cost), named ab and ba"""
    rows = [(a + b, a, b, c) for a, b, c in edges]
    rows += [(b + a, b, a, c) for a, b, c in edges]
    return pd.DataFrame(rows, columns=["id", "source", "target", "cost"]).set_index(
        "id"
    )


def arc_graph(arcs, u_turn=100.0):
    links = arc_links(arcs["source"], arcs["target"])
    back = links["arc"].str[::-1] == links["next"]
    return ArcGraph(arcs["cost"], links.assign(penalty=np.where(back, u_turn, 0.0)))


def make_moves(candidates, **columns):
    steps = candidates.loc[candidates["step"] > 0, ["sequence", "step"]]
    index = pd.MultiIndex.from_frame(steps.drop_duplicates())
    return pd.DataFrame(columns, index=index)


def make_candidates(rows):
    return pd.DataFrame(rows, columns=["sequence", "step", "arc", "position", "cost"])


@pytest.fixture
def square():
    """A square A B C D of sides 10, with a street from B to E"""
    return arc_graph(
        street_arcs(
            [("A", "B", 10), ("B", "C", 10), ("C", "D", 10), ("D", "A", 10)]
            + [("B", "E", 10)]
        )
    )


def test_links():
    arcs = street_arcs([("A", "B", 1), ("B", "C", 1)])
    links = arc_links(arcs["source"], arcs["target"])
    assert sorted(links.itertuples(index=False, name=None)) == [
        ("AB", "BA"),
        ("AB", "BC"),
        ("BA", "AB"),
        ("BC", "CB"),
        ("CB", "BA"),
        ("CB", "BC"),
    ]


def test_dunders(square):
    assert len(square) == 10
    assert "AB" in square and "AC" not in square
    assert repr(square) == "ArcGraph(10 arcs, 22 links)"


def test_route_between_positions(square):
    c = make_candidates([(0, 0, "AB", 0.5, 0.0), (0, 1, "CD", 0.2, 0.0)])
    res = square.match(c, make_moves(c, limit=100.0))
    assert res["route"].isna().tolist() == [True, False]
    assert res["route"].iloc[1] == pytest.approx(5 + 10 + 2)
    assert res["path"].isna().iloc[0]
    assert list(res["path"].iloc[1]) == ["AB", "BC", "CD"]

    parts = route_parts(res)
    assert parts["arc"].tolist() == ["AB", "BC", "CD"]
    assert parts["start"].tolist() == [0.5, 0, 0]
    assert parts["end"].tolist() == [1, 1, 0.2]
    assert parts["step"].tolist() == [1, 1, 1]


def test_turn_back_costs_its_penalty():
    arcs = street_arcs([("A", "B", 10), ("B", "C", 10)])
    c = make_candidates([(0, 0, "AB", 0.5, 0.0), (0, 1, "BA", 0.5, 0.0)])
    res = arc_graph(arcs, 7.0).match(c, make_moves(c, limit=100.0))
    assert res["route"].iloc[1] == pytest.approx(5 + 7 + 5)
    assert list(res["path"].iloc[1]) == ["AB", "BA"]


def test_both_ways_are_compared(square):
    # the stop is as close to both ways: the right one avoids a turn back
    c = make_candidates(
        [(0, 0, "AB", 0.5, 0.0), (0, 1, "BC", 0.5, 0.0), (0, 1, "CB", 0.5, 0.0)]
    )
    res = square.match(c, make_moves(c, limit=100.0))
    assert res["arc"].tolist() == ["AB", "BC"]


def test_same_arc_and_short_way_back(square):
    c = make_candidates([(0, 0, "AB", 0.5, 0.0), (0, 1, "AB", 0.4, 0.0)])
    moves = make_moves(c, limit=100.0)
    assert square.match(c, moves).empty
    res = square.match(c, moves, backward=2)
    assert res["route"].iloc[1] == pytest.approx(1)
    assert list(res["path"].iloc[1]) == ["AB"]
    parts = route_parts(res)
    assert parts[["start", "end"]].values.tolist() == [[0.5, 0.5]]


def test_expected_cost_chooses_the_longer_route(square):
    # to the end of BE, or around the square to the end of DA
    c = make_candidates(
        [(0, 0, "AB", 1.0, 0.0), (0, 1, "BE", 1.0, 0.0), (0, 1, "DA", 1.0, 0.0)]
    )
    assert square.match(c, make_moves(c, limit=50.0))["arc"].iloc[1] == "BE"
    res = square.match(c, make_moves(c, limit=50.0, expected=28.0))
    assert res["arc"].iloc[1] == "DA"


def test_gap(square):
    rows = [(0, 0, "AB", 0.5, 0.0), (0, 1, "CD", 0.5, 0.0), (0, 2, "DA", 0.5, 0.0)]
    c = make_candidates(rows)
    moves = make_moves(c, limit=[12.0, 50.0])
    assert square.match(c, moves).empty
    res = square.match(c, moves, gap_cost=1000)
    assert res["arc"].tolist() == ["AB", "CD", "DA"]
    assert res["path"].isna().tolist() == [True, True, False]
    assert res["route"].isna().tolist() == [True, True, False]
    assert route_parts(res)["arc"].tolist() == ["CD", "DA"]


def test_index_and_columns_are_kept(square):
    c = make_candidates([(7, 1, "BC", 0.5, 0.0), (7, 0, "AB", 0.5, 0.0)])
    c = c.assign(stop=["second", "first"]).set_index(pd.Index([30, 10]))
    res = square.match(c, make_moves(c, limit=100.0))
    assert res.index.tolist() == [10, 30]
    assert res["stop"].tolist() == ["first", "second"]


def random_case(seed):
    """Random streets, and sequences of random candidates"""
    rng = np.random.default_rng(seed)
    names = "ABCDEFGHIJ"
    edges = {tuple(sorted(rng.choice(10, 2, replace=False))) for _ in range(16)}
    arcs = street_arcs([(names[a], names[b], rng.random() * 10) for a, b in edges])
    arcs = arcs[rng.random(len(arcs)) < 0.8]
    rows = [
        (sequence, step, arc, rng.random(), rng.random() * 5)
        for sequence in range(25)
        for step in range(rng.integers(1, 5))
        for arc in rng.choice(arcs.index, rng.integers(1, 4), replace=False)
    ]
    return arcs, make_candidates(rows), rng


def every_cost(arcs, u_turn):
    """Cost from the end of each arc to the end of each other (Floyd-Warshall)"""
    ids = arcs.index
    cost = np.full((len(ids), len(ids)), np.inf)
    links = arc_links(arcs["source"], arcs["target"])
    i, j = ids.get_indexer(links["arc"]), ids.get_indexer(links["next"])
    back = (links["arc"].str[::-1] == links["next"]).to_numpy()
    cost[i, j] = arcs["cost"].to_numpy()[j] + back * u_turn
    for k in range(len(ids)):
        cost = np.minimum(cost, cost[:, [k]] + cost[[k]])
    return pd.DataFrame(cost, index=ids, columns=ids)


@pytest.mark.parametrize("expected", [False, True])
@pytest.mark.parametrize("gap_cost", [None, 12.0])
@pytest.mark.parametrize("seed", range(4))
def test_same_cost_as_every_sequence(seed, gap_cost, expected):
    arcs, c, rng = random_case(seed)
    moves = make_moves(c, limit=0.0)
    moves["limit"] = rng.random(len(moves)) * 40
    if expected:
        moves["expected"] = rng.random(len(moves)) * 20
    between = every_cost(arcs, 3.0)
    gap = np.inf if gap_cost is None else gap_cost

    def move(x, y):
        size = arcs["cost"]
        if x.arc == y.arc:
            route = (y.position - x.position) * size[x.arc]
            route = abs(route) if route >= -1 else np.inf
        else:
            route = between.loc[x.arc, y.arc]
            route += (1 - x.position) * size[x.arc] - (1 - y.position) * size[y.arc]
        setting = moves.loc[(y.sequence, y.step)]
        if route > setting["limit"]:
            return gap
        return abs(route - setting.get("expected", 0)) / 2

    best = {}
    for sequence, rows in c.groupby("sequence"):
        steps = [list(g.itertuples()) for _, g in rows.groupby("step")]
        best[sequence] = min(
            sum(x.cost for x in way) + sum(move(*p) for p in itertools.pairwise(way))
            for way in itertools.product(*steps)
        )
    best = pd.Series(best)
    best = best[np.isfinite(best)]

    graph = arc_graph(arcs, 3.0)
    settings = {"scale": 2, "backward": 1, "gap_cost": gap_cost}
    res = graph.match(c, moves, **settings)
    short = moves.assign(first_limit=0.5)
    pd.testing.assert_frame_equal(res, graph.match(c, short, **settings))

    found = {}
    for sequence, rows in res.groupby("sequence"):
        way = list(rows.itertuples())
        found[sequence] = sum(x.cost for x in way)
        found[sequence] += sum(move(*p) for p in itertools.pairwise(way))
    pd.testing.assert_series_equal(pd.Series(found), best)

    # the length of the parts of a route is its cost, without the penalties
    parts = route_parts(res)
    size = (parts["end"] - parts["start"]) * arcs["cost"].loc[parts["arc"]].to_numpy()
    size = size.groupby([parts["sequence"], parts["step"]]).sum()
    route = res.set_index(["sequence", "step"])["route"].dropna()
    assert (size <= route.loc[size.index] + 1e-9).all()


@pytest.mark.parametrize(
    "change, message",
    [
        ({"arc": "ZZ"}, "arcs of candidates"),
        ({"position": 1.5}, "position"),
        ({"cost": np.nan}, "cost"),
        ({"step": [0, 2]}, "gap|each step"),
    ],
)
def test_wrong_candidates(square, change, message):
    c = make_candidates([(0, 0, "AB", 0.5, 0.0), (0, 1, "BC", 0.5, 0.0)])
    moves = make_moves(c, limit=100.0)
    with pytest.raises(ValueError, match=message):
        square.match(c.assign(**change), moves)


def test_wrong_moves(square):
    c = make_candidates([(0, 0, "AB", 0.5, 0.0), (0, 1, "BC", 0.5, 0.0)])
    moves = make_moves(c, limit=100.0)
    with pytest.raises(ValueError, match="each step"):
        square.match(c, moves.iloc[:0])
    with pytest.raises(ValueError, match="limit"):
        square.match(c, moves.assign(limit=np.inf))
    with pytest.raises(ValueError, match="first_limit"):
        square.match(c, moves.assign(first_limit=0))
    with pytest.raises(ValueError, match="scale"):
        square.match(c, moves, scale=0)


def test_empty(square):
    c = make_candidates([(0, 0, "AB", 0.5, 0.0)])
    res = square.match(c, make_moves(c, limit=100.0))
    assert res["arc"].tolist() == ["AB"]
    assert route_parts(res).empty
    assert square.match(c.iloc[:0], make_moves(c, limit=100.0)).empty


def test_wrong_graph():
    arcs = street_arcs([("A", "B", 1)])
    links = arc_links(arcs["source"], arcs["target"])
    with pytest.raises(ValueError, match="links"):
        ArcGraph(arcs["cost"].iloc[:1], links)
    with pytest.raises(ValueError, match="costs"):
        ArcGraph(-arcs["cost"], links)
