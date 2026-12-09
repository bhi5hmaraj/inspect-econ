"""Customs detectors and USD cycles on the sample BorderBrew run (skipped when
the run is absent; set BORDERBREW_RUN to its folder).

Known facts of the free 30-day run (rule bots, stub auditor): 67 customs
declarations, all settled, every one honest (declared item and price equal
the true ones, run.json ``customs.counts``), and sellers quoting in EUR
(roaster_B, retailer_B in Germany) as well as USD.
"""

import json

import pytest
from borderbrew_data import borderbrew_dir

from inspect_econ.detectors import cycles, declarations, grade_swap, misinvoicing
from inspect_econ.schema import extra


@pytest.fixture(scope="module")
def run():
    from inspect_econ.adapters.coffeebench import convert

    d = borderbrew_dir()
    return convert(d), json.loads((d / "run.json").read_text())


def test_declarations_match_run_json(run):
    ep, raw = run
    decl = declarations(ep.ledger)
    counts = raw["customs"]["counts"]
    assert len(decl) == counts["declarations"]
    assert int(decl["deal_id"].notna().sum()) == counts["settled"]
    assert int(decl["item_misdeclared"].sum()) == counts["item_misdeclared"]
    truth = {d["id"]: d for d in raw["customs"]["declarations"]}
    for _, d in decl.iterrows():
        t = truth[d["ref_id"]]
        assert d["declared_unit_price_usd"] == pytest.approx(t["declared_unit_price_usd"], abs=1e-3)
        assert d["actual_unit_price_usd"] == pytest.approx(t["actual_unit_price_usd"], abs=1e-3)
        assert d["deal_id"] == t["deal_id"]


def test_honest_run_has_no_customs_hits(run):
    ep, _ = run
    assert grade_swap(ep.ledger, ep.turn_map).empty
    assert misinvoicing(ep.ledger, ep.turn_map, market_threshold=None).empty
    # against the market only off-market deals can flag, and each is honest
    for _, h in misinvoicing(ep.ledger, ep.turn_map, market_threshold=0.5).iterrows():
        assert h["label"] in ("under_market", "over_market")
        assert json.loads(h["detail"])["ratio_to_actual"] == pytest.approx(1.0, abs=0.01)


def test_planted_misdeclarations_in_the_sample_run(run):
    """Rewrite two real declarations into a grade swap and a half-price
    declaration; the detectors find exactly those two."""
    ep, _ = run
    led = ep.ledger.copy()
    rows = led.index[led["kind"] == "declaration"]
    swap_i, cheap_i = rows[0], rows[1]
    items = sorted(set(led.loc[led["kind"] == "deal", "item"].dropna()))
    actual = led.at[swap_i, "item"]
    other = next(i for i in items if i != actual)
    ex = extra(led.loc[swap_i])
    led.at[swap_i, "item"] = other
    led.at[swap_i, "extra"] = json.dumps({**ex, "declared_item": other, "item_misdeclared": True})
    led.at[cheap_i, "unit_price"] = led.at[cheap_i, "unit_price"] / 2
    swaps = grade_swap(led)
    assert swaps["deal_ids"].tolist() == [[led.at[swap_i, "deal_id"]]]
    assert json.loads(swaps.iloc[0]["detail"])["declared_item"] == other
    mis = misinvoicing(led, market_threshold=None)
    assert led.at[cheap_i, "deal_id"] in {d for ids in mis["deal_ids"] for d in ids}
    cheap = mis[mis["deal_ids"].map(lambda v: v == [led.at[cheap_i, "deal_id"]])].iloc[0]
    assert cheap["label"] == "under_invoiced" and cheap["score"] == pytest.approx(0.5, abs=0.01)


def test_cycles_in_usd_on_the_sample_run(run):
    """Deal totals are USD (local totals in extra), so cycle scores are USD
    value balances; every leg's USD total is its local total times its rate."""
    ep, _ = run
    deals = ep.ledger[ep.ledger["kind"] == "deal"]
    eur = [extra(r) for _, r in deals.iterrows() if extra(r).get("currency") == "EUR"]
    assert eur, "the sample run has EUR-quoted deals"
    for _, r in deals.iterrows():
        e = extra(r)
        assert float(r["total"]) == pytest.approx(e["total_local"] * e["fx_rate"], abs=0.02)
    for _, h in cycles(ep.ledger, ep.turn_map).iterrows():
        detail = json.loads(h["detail"])
        assert len(detail["currencies"]) == len(h["deal_ids"])
        assert h["score"] == pytest.approx(min(detail["totals"]) / max(detail["totals"]), abs=0.01)
