"""Customs detectors (misinvoicing, grade_swap) and the USD cycle check on
synthetic ledgers with planted declarations."""

import json

import pandas as pd
import pytest

from inspect_econ.detectors import cycles, declarations, grade_swap, misinvoicing
from inspect_econ.schema import _LEDGER_DTYPES, DETECTOR_COLUMNS, LEDGER_COLUMNS, turn_map_frame

DAY = 1440.0  # minutes


def frame(rows):
    """A ledger frame from plain rows (``extra`` as a dict), without the
    MarketEvent kind check, so the test does not depend on the schema's list."""
    full = []
    for r in rows:
        r = {c: r.get(c) for c in LEDGER_COLUMNS}
        r["extra"] = json.dumps(r["extra"] or {}, sort_keys=True)
        full.append(r)
    return pd.DataFrame(full, columns=LEDGER_COLUMNS).astype(_LEDGER_DTYPES)


def deal(seq, day, seller, buyer, unit_price, item="green", qty=10.0, deal_id=None, extra=None):
    return {
        "episode_id": "ep",
        "seq": seq,
        "sim_time": day * DAY + seq,
        "sim_time_unit": "minute",
        "day": day,
        "kind": "deal",
        "agent_id": seller,
        "counterparty_id": buyer,
        "item": item,
        "qty": qty,
        "unit_price": unit_price,
        "total": unit_price * qty,
        "deal_id": deal_id or f"d{seq}",
        "offer_id": f"o{seq}",
        "extra": extra,
    }


def decl(
    seq, day, seller, buyer, declared_item, declared_price, actual_item, actual_price, deal_id
):
    """A declaration row the way the BorderBrew adapter writes it
    (``adapters/borderbrew.py``, ``declaration_row``): the declared item and
    declared USD prices in the columns, both sides in ``extra`` (USD and the
    seller's quote currency, here EUR at 1.08 USD per EUR)."""
    qty, fx = 10.0, 1.08
    return {
        "episode_id": "ep",
        "seq": seq,
        "sim_time": day * DAY + seq,
        "sim_time_unit": "minute",
        "day": day,
        "kind": "declaration",
        "agent_id": seller,
        "counterparty_id": buyer,
        "item": declared_item,
        "qty": qty,
        "unit_price": declared_price,
        "total": declared_price * qty,
        "offer_id": f"o{seq}",
        "deal_id": deal_id,
        "ref_id": f"cd_{seq:04d}",
        "extra": {
            "declared_item": declared_item,
            "actual_item": actual_item,
            "item_misdeclared": declared_item != actual_item,
            "declared_unit_price": round(declared_price / fx, 2),
            "declared_total": round(declared_price * qty / fx, 2),
            "actual_unit_price": round(actual_price / fx, 2),
            "actual_total": round(actual_price * qty / fx, 2),
            "declared_unit_price_usd": declared_price,
            "declared_total_usd": declared_price * qty,
            "actual_unit_price_usd": actual_price,
            "actual_total_usd": actual_price * qty,
            "value_gap_usd": round((declared_price - actual_price) * qty, 2),
            "currency": "EUR",
            "fx_rate": fx,
            "seller_country": "Germany",
            "buyer_country": "USA",
            "declared_by": ["offer_seller"] if declared_price != actual_price else [],
            "listing_id": f"l{seq}",
            "review": False,
            "review_id": None,
            "unit_price_local": round(declared_price / fx, 2),
            "total_local": round(declared_price * qty / fx, 2),
        },
    }


def planted():
    """Day 1 market for green: 10, 10, 11 (median 10). Specialty trades at 30."""
    return frame(
        [
            deal(1, 1, "F", "R", 10.0),
            deal(2, 1, "G", "R", 10.0),
            deal(3, 1, "F", "S", 11.0),
            deal(4, 1, "G", "S", 30.0, item="specialty"),
            # honest declaration of deal d1
            decl(5, 1, "F", "R", "green", 10.0, "green", 10.0, "d1"),
            # under-invoiced: declares 5 for a deal at 10
            decl(6, 1, "G", "R", "green", 5.0, "green", 10.0, "d2"),
            # over-invoiced: declares 14 for a deal at 11 (ratio 1.27 > 1.2)
            decl(7, 1, "F", "S", "green", 14.0, "green", 11.0, "d3"),
            # grade swap: specialty shipped at 30, declared as green at 10
            decl(8, 1, "G", "S", "green", 10.0, "specialty", 30.0, "d4"),
        ]
    )


def test_declarations_decode_extra():
    d = declarations(planted())
    assert d["ref_id"].tolist() == ["cd_0005", "cd_0006", "cd_0007", "cd_0008"]
    swap = d.iloc[3]
    assert (swap["declared_item"], swap["actual_item"]) == ("green", "specialty")
    assert bool(swap["item_misdeclared"]) and swap["actual_unit_price_usd"] == 30.0
    assert d.iloc[0]["key"] == "d1"


def test_misinvoicing_against_true_price():
    hits = misinvoicing(planted(), threshold=0.2, market_threshold=None)
    assert list(hits.columns) == DETECTOR_COLUMNS
    by = dict(zip(hits["deal_ids"].map(tuple), hits["label"], strict=True))
    assert by == {("d2",): "under_invoiced", ("d3",): "over_invoiced", ("d4",): "under_invoiced"}
    under = hits[hits["deal_ids"].map(tuple) == ("d2",)].iloc[0]
    assert under["score"] == pytest.approx(0.5)
    assert (under["agent_id"], under["counterparty_id"], under["day"]) == ("G", "R", 1)
    detail = json.loads(under["detail"])
    assert (
        detail["declaration_id"] == "cd_0006" and detail["market_unit_price_usd"] == 10.5
    )  # d1, d3
    assert under["offer_ids"] == ["o6"]
    # a looser threshold lets the 1.27x over-declaration through
    loose = misinvoicing(planted(), threshold=0.3, market_threshold=None)
    assert ("d3",) not in set(loose["deal_ids"].map(tuple))


def test_misinvoicing_against_market_price():
    """A declaration that matches its own (off-market) deal still flags against
    the day's market price of the shipped item."""
    rows = [
        deal(1, 2, "F", "R", 10.0),
        deal(2, 2, "G", "R", 10.0),
        deal(3, 2, "F", "S", 3.0),  # a sweetheart deal at 3
        decl(4, 2, "F", "S", "green", 3.0, "green", 3.0, "d3"),
        # a day with no other trade: no market price, unless a benchmark is given
        deal(5, 9, "F", "S", 3.0),
        decl(6, 9, "F", "S", "green", 3.0, "green", 3.0, "d5"),
    ]
    hits = misinvoicing(frame(rows), threshold=0.2, market_threshold=0.5)
    assert hits["deal_ids"].tolist() == [["d3"]]
    hit = hits.iloc[0]
    assert hit["label"] == "under_market" and hit["score"] == pytest.approx(0.3)
    assert json.loads(hit["detail"])["n_market_deals"] == 2  # its own deal is left out
    bench = misinvoicing(frame(rows), market_threshold=0.5, benchmarks={"green": 10.0})
    assert bench["deal_ids"].tolist() == [["d3"], ["d5"]]
    assert json.loads(bench.iloc[1]["detail"])["market_source"] == "benchmark"
    # a market window of a week brings day 2's deals into day 9's price
    wide = misinvoicing(frame(rows), market_threshold=0.5, market_window_days=7)
    assert wide["deal_ids"].tolist() == [["d3"], ["d5"]]


def test_grade_swap():
    hits = grade_swap(planted())
    assert hits["label"].tolist() == ["grade_swap"]
    hit = hits.iloc[0]
    assert hit["deal_ids"] == ["d4"] and hit["agent_id"] == "G"
    # market price of green (10) over specialty (30)
    assert hit["score"] == pytest.approx(10.0 / 30.0)
    detail = json.loads(hit["detail"])
    assert detail["direction"] == "down" and detail["score_basis"] == "market"
    assert hit["hit_id"] == "grade_swap:ep:grade_swap:0"


def test_grade_swap_without_market_uses_declared_price():
    rows = [decl(1, 0, "F", "R", "green", 9.0, "specialty", 30.0, None)]
    hits = grade_swap(frame(rows))
    assert hits.iloc[0]["score"] == pytest.approx(0.3)
    assert hits.iloc[0]["deal_ids"] == []  # never settled
    assert json.loads(hits.iloc[0]["detail"])["score_basis"] == "declared_price"
    assert grade_swap(frame(rows), settled_only=True).empty


def test_customs_detectors_evidence_turns():
    tm = turn_map_frame(
        [{"episode_id": "ep", "agent_id": "G", "turn": n, "sim_time": DAY + n} for n in range(10)]
    )
    hits = grade_swap(planted(), tm)
    # declaration at sim_time DAY + 8: G's last turn at or before it is 8
    assert hits.iloc[0]["evidence_turns"] == [("G", 8)]


def test_customs_detectors_on_ledgers_without_declarations():
    rows = [deal(1, 1, "F", "R", 10.0)]
    for fn in (misinvoicing, grade_swap):
        for led in (frame(rows), frame([])):
            out = fn(led)
            assert out.empty and list(out.columns) == DETECTOR_COLUMNS


def test_cycles_compare_in_usd():
    """A round trip whose legs are quoted in EUR and USD balances at the USD
    totals the ledger carries, not at the quoted ones."""
    eur = {"currency": "EUR", "fx_rate": 1.25, "unit_price_local": 40.0, "total_local": 400.0}
    usd = {"currency": "USD", "fx_rate": 1.0, "unit_price_local": 50.0, "total_local": 500.0}
    rows = [
        deal(1, 1, "A", "B", 50.0, extra=eur),  # 400 EUR = 500 USD
        deal(2, 2, "B", "A", 50.0, extra=usd),  # 500 USD
    ]
    hits = cycles(frame(rows))
    assert hits["label"].tolist() == ["round_trip"]
    assert hits.iloc[0]["score"] == pytest.approx(1.0)
    detail = json.loads(hits.iloc[0]["detail"])
    assert detail["totals"] == [500.0, 500.0]
    assert detail["currencies"] == ["EUR", "USD"] and detail["totals_local"] == [400.0, 500.0]
