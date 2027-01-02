import numpy as np
import pandas as pd
import pytest

from pandasgraph import PandasGraph, lowest_cost_ways


def make_links(*rows):
    return pd.DataFrame(rows, columns=["source", "target", "cost"])


def make_ends(*rows):
    return pd.DataFrame(rows, columns=["source", "target"])


def test_ways_are_in_the_order_of_the_travel():
    links = make_links((3, 4, 1.0), (1, 2, 1.0), (2, 3, 1.0), (1, 4, 9.0), (8, 9, 1.0))
    ways = lowest_cost_ways(links, make_ends((8, 9), (1, 4)))
    assert ways["way"].tolist() == [0, 1, 1, 1]
    assert ways["link"].tolist() == [4, 1, 2, 0]


def test_labels_of_the_index_are_returned():
    links = make_links(("a", "b", 1.0), ("x", "y", 1.0)).set_axis(["ab", "xy"])
    ends = make_ends(("x", "y"), ("a", "b")).set_axis([20, 10])
    ways = lowest_cost_ways(links, ends)
    assert ways["way"].tolist() == [20, 10]
    assert ways["link"].tolist() == ["xy", "ab"]


def test_cheapest_of_several_links():
    links = make_links((1, 2, 3.0), (1, 2, 1.0), (1, 2, 2.0))
    assert lowest_cost_ways(links, make_ends((1, 2)))["link"].tolist() == [1]


def test_links_without_cost_are_followed():
    links = make_links((1, 2, 0.0), (2, 3, 0.0), (1, 3, 1.0))
    assert lowest_cost_ways(links, make_ends((1, 3)))["link"].tolist() == [0, 1]


def test_closed_links_are_not_followed():
    links = make_links((1, 2, np.inf), (1, 3, 5.0), (3, 2, 5.0))
    assert lowest_cost_ways(links, make_ends((1, 2)))["link"].tolist() == [1, 2]


def test_ways_without_links():
    """Same source and target, unknown nodes, target out of reach, wrong way"""
    links = make_links((1, 2, 1.0), (3, 4, np.inf))
    ends = make_ends((1, 1), (8, 9), (3, 4), (2, 1))
    with pytest.raises(ValueError, match="nearer"):
        lowest_cost_ways(links, ends)
    for end in ends.index:
        assert lowest_cost_ways(links, ends.loc[[end]]).empty


@pytest.mark.parametrize("links", [[], [(1, 2, np.inf)], [(1, 2, 1.0)]])
def test_nothing_to_follow(links):
    ways = lowest_cost_ways(make_links(*links), make_ends())
    assert ways.empty
    assert list(ways.columns) == ["way", "link"]
    if not links or np.isinf(links[0][2]):
        assert lowest_cost_ways(make_links(*links), make_ends((1, 2))).empty


def test_another_source_nearer_is_an_error():
    links = make_links((1, 2, 5.0), (3, 2, 1.0))
    with pytest.raises(ValueError, match="nearer to the source of another way"):
        lowest_cost_ways(links, make_ends((1, 2), (3, 3)))


def test_a_source_can_have_several_targets():
    links = make_links((1, 2, 1.0), (2, 3, 1.0))
    ways = lowest_cost_ways(links, make_ends((1, 2), (1, 3)))
    assert ways.values.tolist() == [[0, 0], [1, 0], [1, 1]]


@pytest.mark.parametrize("cost", [-1.0, np.nan])
def test_wrong_costs(cost):
    with pytest.raises(ValueError, match="negative or missing"):
        lowest_cost_ways(make_links((1, 2, cost)), make_ends((1, 2)))


def test_missing_nodes():
    with pytest.raises(ValueError, match="nodes"):
        lowest_cost_ways(make_links((1, None, 1.0)), make_ends((1, 2)))


def test_same_costs_as_the_shortest_distances():
    """Random graphs, each with its own nodes, against one search per way"""
    rng = np.random.default_rng(0)
    n, size = 50, 30
    graph = np.repeat(np.arange(n), 90) * size
    links = pd.DataFrame(
        {
            "source": graph + rng.integers(0, size, len(graph)),
            "target": graph + rng.integers(0, size, len(graph)),
            "cost": rng.uniform(1, 10, len(graph)),
        }
    ).query("source != target")
    ends = pd.DataFrame({"source": np.arange(n) * size})
    ends["target"] = ends["source"] + 1
    ends = ends[
        ends["target"].isin(links["target"]) & ends["source"].isin(links["source"])
    ]
    ways = lowest_cost_ways(links, ends)
    steps = links.loc[ways["link"]].reset_index(drop=True)

    # continuous from the source to the target
    first, last = ~ways["way"].duplicated(), ~ways["way"].duplicated(keep="last")
    after = steps["source"].shift(-1)[~last]
    assert (steps["target"][~last] == after).all()
    found = ways.loc[first, "way"]
    assert (steps.loc[first, "source"].array == ends.loc[found, "source"].array).all()
    assert (steps.loc[last, "target"].array == ends.loc[found, "target"].array).all()

    graphs = PandasGraph(
        links["source"], links["target"], weights=links["cost"], directed=True
    )
    distances = graphs.shortest_distances(pd.MultiIndex.from_frame(ends))["cost"]
    costs = (
        steps["cost"].groupby(ways["way"]).sum().reindex(ends.index, fill_value=np.inf)
    )
    assert len(found) > n / 2
    np.testing.assert_allclose(costs, distances)
