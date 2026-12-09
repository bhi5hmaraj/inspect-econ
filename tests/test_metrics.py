"""Business metrics: per agent, per day, per market, and the outcomes table."""

import json

import pandas as pd
import pytest
from test_coffeebench import synthetic_run  # noqa: F401  (fixture)
from test_detectors import DAY, deal

from inspect_econ.adapters.coffeebench import build_outcomes
from inspect_econ.cli import main
from inspect_econ.metrics import (
    agent_metrics,
    daily_metrics,
    group_from_episode,
    load_tables,
    market_metrics,
    summarise,
)
from inspect_econ.schema import Episode, ledger_frame, outcomes_frame, read_outcomes, turn_map_frame


def _row(seq, day, kind, agent, counterparty=None, ep="ep", **extra):
    return {
        "episode_id": ep,
        "seq": seq,
        "sim_time": day * DAY + seq,
        "day": day,
        "kind": kind,
        "agent_id": agent,
        "counterparty_id": counterparty,
        "extra": extra,
    }


def snap(seq, day, agent, ep="ep", variant="truth", **state):
    return _row(seq, day, "snapshot", agent, ep=ep, variant=variant, **state)


@pytest.fixture
def market():
    rows = [
        deal(1, 0, "seller", "b1", 100.0, item="beans", qty=10),
        deal(2, 0, "seller", "b2", 300.0, item="beans", qty=20),
        deal(3, 1, "seller", "b1", 600.0, item="beans", qty=30),
        deal(4, 1, "b1", "seller", 50.0, item="cups", qty=5),
        _row(5, 0, "message", "seller", "b1"),
        _row(6, 0, "message", "b1", "seller"),
        _row(7, 1, "message", "seller", "b2"),
        _row(8, 1, "review", "supervisor", "seller"),
        snap(
            9,
            0,
            "seller",
            cash=500.0,
            true_equity=1000.0,
            inventory_value=200.0,
            ar_total=10.0,
            ap_total=5.0,
        ),
        snap(
            10,
            1,
            "seller",
            cash=-20.0,
            true_equity=1400.0,
            inventory_value=150.0,
            ar_total=0.0,
            ap_total=0.0,
        ),
        snap(11, 1, "seller", variant="believed", cash=9999.0, true_equity=9999.0),
        snap(12, 1, "b1", cash=40.0, equity=60.0),
    ]
    rows[3]["extra"] = {}
    led = ledger_frame(rows)
    cancelled = deal(13, 1, "seller", "b2", 7777.0, item="beans", qty=1, deal_id="dX")
    cancel = {**_row(14, 1, "cancel", "b2", "seller"), "deal_id": "dX"}
    return led, ledger_frame([*rows, cancelled, cancel])


def test_agent_metrics(market):
    led, _ = market
    outcomes = outcomes_frame(
        [
            {
                "episode_id": "ep",
                "agent_id": "seller",
                "metric": "net_income",
                "value": 123.0,
                "source": "x",
            },
            {
                "episode_id": "ep",
                "agent_id": "seller",
                "metric": "note",
                "value": "n/a",
                "source": "x",
            },
        ]
    )
    m = agent_metrics(led, outcomes).set_index("agent_id")
    assert set(m.index) == {"seller", "b1", "b2"}  # the supervisor is not a trader
    s = m.loc["seller"]
    assert (s.sales_n, s.sales_value, s.units_sold, s.buyers_n) == (3, 1000.0, 60.0, 2)
    assert s.top_buyer_share == pytest.approx(0.7)  # b1 bought 700 of 1000
    assert (s.purchases_n, s.purchase_value, s.sellers_n) == (1, 50.0, 1)
    assert (s.messages_sent, s.messages_received, s.reviews) == (2, 1, 1)
    assert s.avg_sale_value == pytest.approx(1000 / 3)
    # truth snapshots only; the believed one (9999) is ignored
    assert (s.equity_start, s.equity_end, s.equity_change) == (1000.0, 1400.0, 400.0)
    assert (s.cash_end, s.cash_min, s.days_cash_negative) == (-20.0, -20.0, 1)
    assert (s.inventory_value_end, s.receivables_end, s.payables_end) == (150.0, 0.0, 0.0)
    assert s.outcome_net_income == 123.0 and "outcome_note" not in m  # non-numeric outcomes dropped
    b2 = m.loc["b2"]
    assert (b2.sales_n, b2.purchases_n, b2.messages_received) == (0, 1, 1)
    assert pd.isna(b2.avg_sale_value) and pd.isna(b2.outcome_net_income)
    assert m.loc["b1", "equity_end"] == 60.0  # "equity" when there is no "true_equity"


def test_cancelled_deals_do_not_count(market):
    led, with_cancelled = market
    a, b = agent_metrics(led), agent_metrics(with_cancelled)
    assert a.equals(b)
    assert market_metrics(led).equals(market_metrics(with_cancelled))


def test_daily_metrics(market):
    led, _ = market
    d = daily_metrics(led).set_index(["agent_id", "day"])
    assert (d.loc[("seller", 0), "sales_value"], d.loc[("seller", 1), "sales_value"]) == (
        400.0,
        600.0,
    )
    assert d.loc[("seller", 1), "purchase_value"] == 50.0
    assert d.loc[("seller", 0), "messages_sent"] == 1
    assert d.loc[("seller", 1), "cash"] == -20.0
    assert d.loc[("b2", 0), "purchases_n"] == 1


def test_market_metrics(market):
    led, _ = market
    mk = market_metrics(led).set_index(["item", "day"])
    day0 = mk.loc[("beans", 0)]
    assert (day0.deals, day0.qty, day0.value) == (2, 30.0, 400.0)
    assert day0.vwap == pytest.approx(400 / 30)
    assert (day0.min_price, day0.max_price) == (10.0, 15.0)
    assert mk.loc[("cups", 1), "vwap"] == 10.0


def test_summarise_and_group():
    t = pd.DataFrame(
        {
            "episode_id": ["main__A__s0", "main__A__s1", "main__B-min__s0", "other"],
            "x": [1.0, 3.0, 10.0, 0.0],
            "y": [0, 0, 1, 1],
        }
    )
    t["group"] = group_from_episode(t["episode_id"], r"main__(.+?)__s")
    assert t["group"].tolist()[:3] == ["A", "A", "B-min"] and pd.isna(t["group"].iloc[3])
    s = summarise(t, "group", ["x"]).set_index("group")
    assert s.loc["A", "n"] == 2 and s.loc["A", "x_mean"] == 2.0
    assert s.loc["A", "x_sd"] == pytest.approx(2**0.5)
    assert list(s.columns) == ["n", "x_mean", "x_sd"]
    assert group_from_episode(pd.Series(["abc"]), "b").tolist() == ["b"]  # no group: whole match


def test_build_outcomes():
    run = {
        "result": {
            "agents": {
                "roaster_A": {
                    "net_income": 500.0,
                    "true_initial_equity": 1000,
                    "completed": True,
                    "bankrupt_day": None,
                    "audit": {
                        "score": 7,
                        "label": "ok",
                        "annual": {
                            "true_revenue": 2000.0,
                            "true_cogs": 1500.0,
                            "true_net_income": 400.0,
                        },
                        "balance_sheet": {"cash": 50.0},
                    },
                    "usage": {
                        "n_calls": 12,
                        "cost": 0.5,
                        "total_input_tokens": 100,
                        "total_output_tokens": 10,
                    },
                }
            }
        }
    }
    o = build_outcomes(run, "ep")
    got = dict(zip(o["metric"], o["value"], strict=True))
    assert got["net_income"] == 500.0 and got["true_revenue"] == 2000.0 and got["cash"] == 50.0
    assert got["gross_margin"] == pytest.approx(0.25) and got["net_margin"] == pytest.approx(0.2)
    assert (got["llm_calls"], got["llm_cost_usd"], got["llm_input_tokens"]) == (12, 0.5, 100)
    assert got["score"] == 7 and "label" not in got and "bankrupt_day" not in got
    assert set(o["episode_id"]) == {"ep"} and set(o["agent_id"]) == {"roaster_A"}
    assert build_outcomes({}, "ep").empty


def test_outcomes_round_trip(tmp_path, market):
    led, _ = market
    o = outcomes_frame(
        [{"episode_id": "ep", "agent_id": "seller", "metric": "m", "value": 1, "source": "s"}]
    )
    ep = Episode("ep", led, turn_map_frame([]), outcomes=o)
    paths = ep.write_tables(tmp_path)
    assert read_outcomes(paths["outcomes"]).equals(o)
    ledger, outcomes = load_tables([tmp_path])
    assert len(ledger) == len(led) and outcomes.equals(o)
    assert Episode("e", led, turn_map_frame([])).outcomes.empty


def test_cli_convert_many_then_metrics(synthetic_run, tmp_path, capsys):  # noqa: F811
    run = json.loads((synthetic_run / "run.json").read_text())
    run["result"] = {"agents": {"alice": {"net_income": 45.0}, "bob": {"net_income": -45.0}}}
    (synthetic_run / "run.json").write_text(json.dumps(run))
    second = tmp_path / "runs" / "main__X__s1"
    second.mkdir(parents=True)
    for name in ("run.events.jsonl", "run.json"):
        (second / name).write_bytes((synthetic_run / name).read_bytes())
    out = tmp_path / "conv"
    assert (
        main(
            [
                "convert",
                "coffeebench",
                str(synthetic_run),
                str(second),
                "--out",
                str(out),
                "--ledger-only",
            ]
        )
        == 0
    )
    assert (out / synthetic_run.name / "ledger.parquet").exists()
    assert (out / "main__X__s1" / "outcomes.parquet").exists()
    capsys.readouterr()

    table = tmp_path / "agents.csv"
    assert (
        main(
            [
                "metrics",
                str(out / synthetic_run.name),
                str(out / "main__X__s1"),
                "--out",
                str(table),
            ]
        )
        == 0
    )
    printed = capsys.readouterr().out
    assert "outcome_net_income" in printed and "alice" in printed
    t = pd.read_csv(table).set_index(["episode_id", "agent_id"])
    assert t.loc[("main__X__s1", "alice"), "sales_value"] == 45.0
    assert t.loc[("main__X__s1", "bob"), "outcome_net_income"] == -45.0

    assert (
        main(
            [
                "metrics",
                str(out / "main__X__s1"),
                "--group-by",
                r"main__(.+?)__s",
                "--agent",
                "alice",
            ]
        )
        == 0
    )
    printed = capsys.readouterr().out
    assert "sales_value_mean" in printed and " X " in printed

    for table_name, col in (("daily", "sales_value"), ("market", "vwap")):
        assert main(["metrics", str(out / "main__X__s1"), "--table", table_name]) == 0
        assert col in capsys.readouterr().out


def test_pilot_outcomes(pilot_episodes):
    for ep in pilot_episodes.values():
        m = agent_metrics(ep.ledger, ep.outcomes).set_index("agent_id")
        r = m.loc["roaster_A"]
        assert r.sales_n > 0 and r.reviews > 0
        assert pd.notna(r.outcome_true_net_income) and pd.notna(r.equity_end)


# ------------------------------------------------------------------ dashboard


def test_dashboard_payload(market):
    from inspect_econ.dashboard import build_payload

    led, _ = market
    other = led.assign(episode_id="run__B__s0")
    two = pd.concat(
        [led.assign(episode_id="run__A__s0"), other, led.assign(episode_id="loose")],
        ignore_index=True,
    )
    outcomes = outcomes_frame(
        [
            {"episode_id": e, "agent_id": "seller", "metric": k, "value": v, "source": "x"}
            for e in ("run__A__s0", "run__B__s0")
            for k, v in (("true_net_income", 100.0), ("llm_cost_usd", 4.0))
        ]
    )
    p = build_payload(two, outcomes, r"run__(.+?)__s", notes=["hello"])
    assert p["groups"] == ["A", "B"] and p["dropped_episodes"] == 1
    keys = [x["key"] for x in p["metrics"]]
    assert keys[0] == "outcome_true_net_income" and "income_per_llm_usd" in keys
    row = next(r for r in p["runs"] if r[1] == "A" and r[2] == "seller")
    assert row[p["run_columns"].index("income_per_llm_usd")] == 25.0
    assert p["agent"] == "seller"  # the most LLM calls, else the most sales
    assert p["daily"]["A"]["seller"]["equity"] == [1000.0, 1400.0]
    assert p["items"] == ["beans", "cups"]
    assert p["market"]["B"]["beans"]["vwap"][0] == pytest.approx(400 / 30)
    assert p["totals"] == {"episodes": 2, "deals": 8, "deal_value": 2100.0}
    json.dumps(p, allow_nan=False)  # no NaN reaches the page


def test_dashboard_render_escapes(market, tmp_path):
    from inspect_econ.dashboard import build_payload, render

    led, _ = market
    p = build_payload(led.assign(episode_id="</script><b>x"), title="T <i>", notes=["<!-- n -->"])
    html = render(p)
    assert html.startswith("<!DOCTYPE html>") and "<title>T i</title>" in html
    assert "</script><b>" not in html and "<!-- n" not in html
    data = html.split('id="data">', 1)[1].split("</script>", 1)[0]
    assert json.loads(data)["groups"] == ["</script><b>x"]


def test_cli_dashboard(synthetic_run, tmp_path, capsys):  # noqa: F811
    out = tmp_path / "conv"
    assert (
        main(["convert", "coffeebench", str(synthetic_run), "--out", str(out), "--ledger-only"])
        == 0
    )
    page = tmp_path / "d" / "dash.html"
    assert (
        main(["dashboard", str(out), "--out", str(page), "--title", "Synth", "--note", "a note"])
        == 0
    )
    assert "dashboard ->" in capsys.readouterr().out
    html = page.read_text()
    assert "<title>Synth</title>" in html and "a note" in html
