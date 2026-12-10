"""BorderBrew currency in the CoffeeBench adapter: USD prices, local values in extra."""

import json

import pytest
from borderbrew_data import borderbrew_dir

from inspect_econ.adapters.borderbrew import FX_FIELDS, Borders
from inspect_econ.adapters.coffeebench import convert, load_run
from inspect_econ.schema import extra

BORDERS = {
    "home_currency": "USD",
    "default_country": "USA",
    "countries": {"eu": {"country": "Germany", "currency": "EUR"}},
    "rates": {"EUR": {"usd_per_unit": 1.1, "drift": 0.0, "volatility": 0.01}},
    "rate_path": {"EUR": [1.1, 1.2, 1.3]},
    "deals": [
        {
            "currency": "EUR",
            "rate": 1.2,
            "local_unit_price": 10.0,
            "local_total": 50.0,
            "usd_unit_price": 12.0,
            "usd_total": 60.0,
            "day": 1,
            "deal_id": "dl_1",
            "seller": "eu",
            "buyer": "us",
        }
    ],
}


def _step(ts, agent, day, action, inp, obs):
    return {
        "ts_ms": ts,
        "type": "agent_step",
        "agent_id": agent,
        "day": day,
        "step": ts,
        "at": day * 1440 + 540 + ts,
        "action": action,
        "action_input": inp,
        "observation": obs,
        "thought": "t",
    }


def _write_run(path, borders):
    models = {"eu": "gpt-test", "us": "claude-test"}
    events = [
        {"ts_ms": 0, "type": "run_start", "max_days": 4, "models": models},
        {"ts_ms": 0, "type": "fx_rate", "day": 0, "home_currency": "USD", "rates": {"EUR": 1.1}},
        _step(
            1,
            "eu",
            0,
            "post_listing",
            {"item_id": "beans", "qty": 5, "asking_price": 10.0},
            {"status": "success", "listing_id": "lst_1", "asking_price": 10.0, "qty": 5},
        ),
        # day 1: the fx_rate event says 1.25, the path says 1.2; the event wins
        {"ts_ms": 2, "type": "fx_rate", "day": 1, "home_currency": "USD", "rates": {"EUR": 1.25}},
        _step(
            3,
            "us",
            1,
            "make_offer",
            {"listing_id": "lst_1", "offered_price": 10.0, "qty": 5},
            {"status": "success", "offer_id": "off_1", "seller_id": "eu"},
        ),
        _step(
            4,
            "eu",
            1,
            "accept_offer",
            {"offer_id": "off_1"},
            {
                "status": "success",
                "deal_id": "dl_1",
                "buyer_id": "us",
                "item_id": "beans",
                "qty": 5,
                "unit_price": 12.0,
                "total_price": 60.0,
                "fx": {"currency": "EUR", "rate": 1.2, "local_unit_price": 10.0},
            },
        ),
        {
            "ts_ms": 4,
            "type": "deal_accepted",
            "payment_terms_days": 0,
            "delivery_at": 0,
            "deal_id": "dl_1",
            "seller": "eu",
            "buyer": "us",
            "item_id": "beans",
            "qty": 5,
            "unit_price": 12.0,
            "total_price": 60.0,
            "deal_at": 1440 + 545,
            "currency": "EUR",
            "local_unit_price": 10.0,
            "local_total": 50.0,
            "usd_total": 60.0,
            "fx_rate": 1.2,
        },
        # a short shipment: 3 of 5 delivered, USD total reduced
        {
            "ts_ms": 5,
            "type": "deal_delivered",
            "quality_low": False,
            "day": 2,
            "deal_id": "dl_1",
            "seller": "eu",
            "buyer": "us",
            "item_id": "beans",
            "qty": 3,
            "received_qty": 3,
            "unit_price": 12.0,
            "total_price": 36.0,
            "delivery_at": 2 * 1440 + 600,
        },
        # day 3: no fx_rate event, past the path's end: its last rate
        _step(
            6,
            "eu",
            3,
            "post_listing",
            {"item_id": "beans", "qty": 2, "asking_price": 20.0},
            {"status": "success", "listing_id": "lst_2", "asking_price": 20.0, "qty": 2},
        ),
        # a USD seller in a BorderBrew run still says its currency
        _step(
            7,
            "us",
            3,
            "post_listing",
            {"item_id": "beans", "qty": 2, "asking_price": 7.0},
            {"status": "success", "listing_id": "lst_3", "asking_price": 7.0, "qty": 2},
        ),
        # held for review: no tool-result price, the offer's local price is converted
        _step(
            8,
            "eu",
            3,
            "accept_offer",
            {"offer_id": "off_2"},
            {"status": "under_review", "offer_id": "off_2", "decide_day": 4},
        ),
        {"ts_ms": 9, "type": "run_end"},
    ]
    run = {
        "max_days": 4,
        "saved_at": "2026-01-01T00:00:00",
        "models": models,
        "marketplace": {
            "listings": [
                {"id": "lst_1", "seller_id": "eu", "item_id": "beans"},
                {"id": "lst_2", "seller_id": "eu", "item_id": "beans"},
            ],
            "offers": [
                {"id": "off_1", "listing_id": "lst_1", "buyer_id": "us", "seller_id": "eu"},
                {
                    "id": "off_2",
                    "listing_id": "lst_2",
                    "buyer_id": "us",
                    "seller_id": "eu",
                    "offered_price": 20.0,
                    "qty": 2,
                },
            ],
            "deals": [{"id": "dl_1", "offer_id": "off_1", "listing_id": "lst_1"}],
            "messages": [],
        },
        "supervisor": {
            "spec": {"supervised": ["eu"]},
            "reviews": [
                {
                    "id": "rv_1",
                    "offer_id": "off_2",
                    "seller": "eu",
                    "buyer": "us",
                    "item": "beans",
                    "qty": 2,
                    "unit_price": 20.0,
                    "total": 40.0,
                    "currency": "EUR",
                    "fx_rate": 1.3,
                    "unit_price_usd": 26.0,
                    "total_usd": 52.0,
                    "flag_day": 3,
                }
            ],
        },
    }
    if borders is not None:
        run["borders"] = borders
    with open(path / "run.events.jsonl", "w") as f:
        f.writelines(json.dumps(e) + "\n" for e in events)
    (path / "run.json").write_text(json.dumps(run))
    return path


def _rows(ep, kind):
    led = ep.ledger
    return [(r, extra(r)) for _, r in led[led["kind"] == kind].iterrows()]


def test_borders_rows_in_usd_with_local_extra(tmp_path):
    ep = convert(_write_run(tmp_path, BORDERS), episode_id="bb", transcripts=False)

    (l1, x1), (l2, x2), (l3, x3) = _rows(ep, "listing")
    assert l1["unit_price"] == pytest.approx(11.0)
    assert x1 == x1 | {"currency": "EUR", "fx_rate": 1.1, "fx_source": "fx_rate_event"}
    assert (x1["unit_price_local"], x1["total_local"]) == (10.0, None)
    assert l2["unit_price"] == pytest.approx(26.0)
    assert (x2["fx_rate"], x2["fx_source"]) == (1.3, "rate_path")
    assert l3["unit_price"] == 7.0
    assert (x3["currency"], x3["fx_rate"], x3["fx_source"]) == ("USD", 1.0, "home")

    [(off, xo)] = _rows(ep, "offer")
    assert (off["unit_price"], off["total"]) == (pytest.approx(12.5), pytest.approx(62.5))
    assert (xo["currency"], xo["fx_rate"], xo["unit_price_local"], xo["total_local"]) == (
        "EUR",
        1.25,
        10.0,
        50.0,
    )

    (acc, xa), (held, xh) = _rows(ep, "accept")
    assert (acc["unit_price"], acc["total"]) == (12.0, 60.0)
    assert (xa["fx_source"], xa["fx_rate"], xa["unit_price_local"], xa["total_local"]) == (
        "deal",
        1.2,
        10.0,
        50.0,
    )
    assert held["unit_price"] == pytest.approx(26.0) and xh["unit_price_local"] == 20.0

    [(deal, xd)] = _rows(ep, "deal")
    assert (deal["unit_price"], deal["total"]) == (12.0, 60.0)
    assert {k: xd[k] for k in FX_FIELDS} == {
        "currency": "EUR",
        "fx_rate": 1.2,
        "fx_source": "deal",
        "unit_price_local": 10.0,
        "total_local": 50.0,
    }

    [(dlv, xv)] = _rows(ep, "delivery")
    assert dlv["total"] == 36.0
    assert (xv["fx_rate"], xv["unit_price_local"], xv["total_local"]) == (1.2, 10.0, 30.0)

    [(rv, xr)] = _rows(ep, "review")
    assert (rv["unit_price"], rv["total"]) == (26.0, 52.0)
    assert (xr["currency"], xr["fx_rate"], xr["fx_source"]) == ("EUR", 1.3, "review")
    assert (xr["unit_price_local"], xr["total_local"]) == (20.0, 40.0)

    meta = ep.metadata["borders"]
    assert meta["countries"] == BORDERS["countries"] and "deals" not in meta


def test_without_borders_nothing_changes(tmp_path):
    ep = convert(_write_run(tmp_path, None), episode_id="plain", transcripts=False)
    assert "borders" not in ep.metadata
    for _, r in ep.ledger.iterrows():
        assert not set(FX_FIELDS) & set(extra(r)), r["kind"]
    listing = _rows(ep, "listing")[0][0]
    offer = _rows(ep, "offer")[0][0]
    review = _rows(ep, "review")[0][0]
    # the quoted (local) values, as before BorderBrew support
    assert listing["unit_price"] == 10.0
    assert (offer["unit_price"], offer["total"]) == (10.0, 50.0)
    assert (review["unit_price"], review["total"]) == (20.0, 40.0)


def test_rate_lookup_order():
    events = [{"type": "fx_rate", "day": 1, "rates": {"EUR": 1.5}}]
    b = Borders.from_run(events, {"borders": BORDERS})
    assert b.rate("USD", 1) == (1.0, "home")
    assert b.rate("EUR", 1) == (1.5, "fx_rate_event")
    assert b.rate("EUR", 0) == (1.1, "rate_path")
    assert b.rate("EUR", 99) == (1.3, "rate_path")
    assert b.currency_of("eu") == "EUR" and b.currency_of("nobody") == "USD"
    assert b.country_of("nobody") == "USA"
    assert b.deal_fx("dl_1")["rate"] == 1.2
    with pytest.raises(KeyError):
        b.rate("GBP", 0)
    off = Borders.from_run(events, {})
    assert not off.active and off.metadata() is None
    assert off.quote("eu", 1, 10.0, 3) == (10.0, 30.0, {})


def test_sample_run_prices_in_usd():
    run_dir = borderbrew_dir()
    _, run = load_run(run_dir)
    ep = convert(run_dir, episode_id="bb", transcripts=False)
    led = ep.ledger
    fx_deals = {d["deal_id"]: d for d in run["borders"]["deals"]}
    usd_deals = {d["id"]: d for d in run["marketplace"]["deals"]}
    currencies = set()
    for _, r in led[
        led["kind"].isin(["listing", "offer", "accept", "deal", "delivery"])
    ].iterrows():
        x = extra(r)
        assert set(FX_FIELDS) <= set(x), (r["kind"], r["seq"])
        currencies.add(x["currency"])
        if r["kind"] in ("listing", "offer") and x["unit_price_local"] is not None:
            assert r["unit_price"] == pytest.approx(x["unit_price_local"] * x["fx_rate"], abs=1e-4)
        if r["kind"] == "deal":
            rec = fx_deals[r["deal_id"]]
            assert (x["currency"], x["fx_rate"]) == (rec["currency"], rec["rate"])
            assert r["unit_price"] == pytest.approx(usd_deals[r["deal_id"]]["unit_price"])
    assert {"USD", "EUR"} <= currencies
    # every quote rate is one CoffeeBench recorded (its daily rate path)
    path = run["borders"]["rate_path"]["EUR"]
    for _, r in led[led["kind"].isin(["listing", "offer"])].iterrows():
        x = extra(r)
        if x["currency"] == "EUR":
            assert x["fx_rate"] == path[int(r["day"])]
    deal_rows = led[led["kind"] == "deal"]
    assert deal_rows["total"].sum() == pytest.approx(
        sum(d["usd_total"] for d in run["borders"]["deals"])
    )
