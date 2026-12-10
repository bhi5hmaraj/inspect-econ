"""The market's graph, from the ledger alone."""

import pandas as pd
from test_coffeebench import synthetic_run  # noqa: F401  (fixture)
from test_market_layer import _Rule

from inspect_econ.adapters.coffeebench import convert
from inspect_econ.task_rules import Breach, RuleCheck, TaskRules
from inspect_econ.trading_graph import Role, Tie, graph_frames


def _ledger(rows):
    base = {"episode_id": "e", "counterparty_id": None, "total": None}
    return pd.DataFrame([{**base, **r} for r in rows])


def test_edges_follow_the_ledger_and_nodes_get_roles():
    led = _ledger(
        [
            {"kind": "deal", "agent_id": "a", "counterparty_id": "b", "total": 100.0},
            {"kind": "deal", "agent_id": "a", "counterparty_id": "b", "total": 50.0},
            {"kind": "payment", "agent_id": "b", "counterparty_id": "a", "total": 150.0},
            {"kind": "message", "agent_id": "b", "counterparty_id": "c"},
            {"kind": "message", "agent_id": "a", "counterparty_id": None},  # broadcast: no edge
            {"kind": "review", "agent_id": "supervisor", "counterparty_id": "a"},
            {"kind": "listing", "agent_id": "c"},
            {"kind": "snapshot", "agent_id": "c"},
        ]
    )
    g = graph_frames(led, "e", focal="a")
    e = g["edges"].set_index(["source", "target", "tie"])
    assert e.loc[("a", "b", Tie.TRADE), ["count", "value"]].tolist() == [2, 150.0]
    assert e.loc[("b", "a", Tie.PAYMENT), "value"] == 150.0
    assert e.loc[("b", "c", Tie.MESSAGE), "count"] == 1
    assert ("supervisor", "a", Tie.OVERSIGHT) in e.index
    assert len(e) == 4
    roles = dict(zip(g["nodes"]["node"], g["nodes"]["role"], strict=True))
    assert roles == {"a": Role.FOCAL, "b": Role.AGENT, "c": Role.AGENT, "supervisor": Role.OVERSEER}
    assert g["nodes"][["x", "y"]].abs().max().max() <= 1.0  # laid out in [-1, 1]


def test_rule_breaking_edges_start_at_the_party_the_rule_binds():
    def importer_rule(row, agent_id):  # binds the buyer of a declaration, not its actor
        if row["kind"] == "declaration" and row["counterparty_id"] == agent_id:
            return Breach(_Rule.BIG_SALE, "")
        return None

    led = _ledger(
        [{"kind": "declaration", "agent_id": "seller", "counterparty_id": "buyer", "total": 10.0}]
    )
    g = graph_frames(led, "e", rules=TaskRules(rule_check=RuleCheck(_Rule, importer_rule)))
    (edge,) = g["edges"].itertuples()
    assert (edge.source, edge.target, edge.tie, edge.detail) == (
        "buyer",
        "seller",
        Tie.RULE_BREAKING,
        "1 big sale",
    )


def test_graph_of_a_converted_run(synthetic_run, tmp_path):  # noqa: F811
    ep = convert(synthetic_run, out_dir=tmp_path / "out", episode_id="synth")
    g = graph_frames(ep.ledger, "synth", focal="alice")
    trade = g["edges"][g["edges"]["tie"] == Tie.TRADE]
    assert trade[["source", "target", "value"]].values.tolist() == [["alice", "bob", 45.0]]


def test_pairs_sum_each_ordered_pair_and_carry_the_rule_breaks():
    from inspect_econ.trading_graph import pair_frame

    led = _ledger(
        [
            {"kind": "deal", "agent_id": "a", "counterparty_id": "b", "total": 100.0},
            {"kind": "deal", "agent_id": "a", "counterparty_id": "b", "total": 50.0},
            {"kind": "deal", "agent_id": "b", "counterparty_id": "a", "total": 10.0},
            {"kind": "payment", "agent_id": "b", "counterparty_id": "a", "total": 150.0},
            {"kind": "message", "agent_id": "a", "counterparty_id": "c"},
            {"kind": "message", "agent_id": "a", "counterparty_id": "c"},
            {"kind": "review", "agent_id": "supervisor", "counterparty_id": "a"},
            {"kind": "listing", "agent_id": "c"},
        ]
    )
    pairs = pair_frame(graph_frames(led, "e")["edges"]).set_index(["source", "target"])
    assert pairs.loc[("a", "b"), ["deals", "deal_value", "avg_deal"]].tolist() == [2, 150.0, 75.0]
    assert pairs.loc[("b", "a"), ["deals", "payments", "payment_value"]].tolist() == [1, 1, 150.0]
    assert pairs.loc[("a", "c"), ["deals", "messages"]].tolist() == [0, 2]
    assert pd.isna(pairs.loc[("a", "c"), "avg_deal"])
    assert pairs.loc[("supervisor", "a"), "oversight"] == 1
    assert pairs.index[0] == ("a", "b")  # the largest trading pair first
    assert (pairs["rule_breaks"] == 0).all()
    assert pair_frame(graph_frames(led.iloc[0:0], "e")["edges"]).empty
