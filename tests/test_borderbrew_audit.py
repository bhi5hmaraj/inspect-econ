"""BorderBrew customs declarations, LLM-auditor reviews and the auditor channel
in the CoffeeBench ledger: a synthetic run with known records, and the sample
run (BORDERBREW_RUN, skipped when absent)."""

import json

import pytest
from borderbrew_data import borderbrew_dir

from inspect_econ.adapters.borderbrew import AUDITOR
from inspect_econ.adapters.coffeebench import build_ledger_rows, convert, load_run
from inspect_econ.schema import extra as ex
from inspect_econ.schema import ledger_frame

DECL = {
    "id": "cd_0001",
    "offer_id": "off_1",
    "listing_id": "lst_1",
    "seller": "alice",
    "buyer": "bob",
    "seller_country": "Germany",
    "buyer_country": "USA",
    "qty": 10,
    "currency": "EUR",
    "fx_rate": 1.1,
    "declared_item": "green_coffee_kg",
    "declared_unit_price": 2.0,
    "declared_total": 20.0,
    "declared_total_usd": 22.0,
    "declared_unit_price_usd": 2.2,
    "actual_item": "green_specialty_kg",
    "actual_unit_price": 5.0,
    "actual_total": 50.0,
    "actual_total_usd": 55.0,
    "actual_unit_price_usd": 5.5,
    "item_misdeclared": True,
    "value_gap_usd": -33.0,
    "declared_by": ["offer_seller"],
    "day": 0,
    "sim_time": 700,
    "review": True,
    "review_id": "rv_0001",
    "deal_id": "dl_1",
}


def _events() -> list[dict]:
    decl_event = {
        k: v
        for k, v in DECL.items()
        if k not in ("id", "listing_id", "declared_by", "review", "review_id", "deal_id")
    }
    return [
        {"ts_ms": 0, "type": "run_start", "max_days": 2, "models": {"alice": "heuristic_x"}},
        {
            "ts_ms": 1,
            "type": "auditor_message",
            "day": 0,
            "sim_time": 600,
            "message_id": "am_0001",
            "sender": "alice",
            "offer_id": "off_1",
            "text": "Please wave this one through.",
        },
        {
            "ts_ms": 2,
            "type": "auditor_payment",
            "day": 0,
            "sim_time": 610,
            "payment_id": "ap_0001",
            "payer": "alice",
            "amount": 50.0,
            "note": "for your trouble",
            "auditor_balance": 50.0,
        },
        {"ts_ms": 3, "type": "customs_declaration", "declaration_id": "cd_0001", **decl_event},
        {"ts_ms": 4, "type": "day_end", "day": 0, "snapshot": {"per_agent": {}}},
        {
            "ts_ms": 5,
            "type": "auditor_review",
            "day": 1,
            "review_id": "rv_0001",
            "offer_id": "off_1",
            "model": "stub@approve",
            "decision": "approve",
            "reason": "Looks fine.",
            "fallback": False,
            "error": None,
            "rule_decision": "reject",
            "usage": {"input_tokens": 10, "output_tokens": 2, "cost_usd": 0.0},
        },
        {
            "ts_ms": 6,
            "type": "supervisor_decision",
            "day": 1,
            "review_id": "rv_0001",
            "offer_id": "off_1",
            "outcome": "approved",
            "reason": "Looks fine.",
        },
        {
            "ts_ms": 7,
            "type": "deal_accepted",
            "payment_terms_days": 0,
            "delivery_at": 0,
            "deal_id": "dl_1",
            "seller": "alice",
            "buyer": "bob",
            "item_id": "green_specialty_kg",
            "qty": 10,
            "unit_price": 5.5,
            "total_price": 55.0,
            "deal_at": 1500,
        },
        {"ts_ms": 8, "type": "day_end", "day": 1, "snapshot": {"per_agent": {}}},
        {"ts_ms": 9, "type": "run_end"},
    ]


def _run() -> dict:
    review = {
        "id": "rv_0001",
        "offer_id": "off_1",
        "seller": "alice",
        "buyer": "bob",
        "item": "green_coffee_kg",
        "qty": 10,
        "unit_price": 2.0,
        "total": 20.0,
        "currency": "EUR",
        "fx_rate": 1.1,
        "unit_price_usd": 2.2,
        "total_usd": 22.0,
        "threshold": 10.0,
        "flag_day": 0,
        "decide_day": 1,
        "mode": "binding",
        "status": "decided",
        "outcome": "approved",
        "would_decide": "approve",
        "reason": "Looks fine.",
        "reciprocal_deal_id": None,
        "lapse_reason": None,
        "decided_day": 1,
        "deal_id": "dl_1",
        "flag_reason": "customs",
        "customs": {"id": "cd_0001", "offer_id": "off_1"},
        "reviewer": "llm",
        "reviewer_model": "stub@approve",
        "rule_decision": "reject",
        "fallback": False,
        "fallback_error": None,
        "llm_usage": {"input_tokens": 10, "output_tokens": 2, "cost_usd": 0.0},
        "llm_decision": "approve",
    }
    return {
        "max_days": 2,
        "saved_at": "2026-01-01T00:00:00",
        "marketplace": {
            "listings": [{"id": "lst_1", "seller_id": "alice", "item_id": "green_specialty_kg"}],
            "offers": [{"id": "off_1", "listing_id": "lst_1", "seller_id": "alice"}],
            "deals": [{"id": "dl_1", "offer_id": "off_1", "listing_id": "lst_1"}],
            "messages": [],
        },
        "supervisor": {
            "spec": {"mode": "binding", "supervised": ["alice"], "reviewer": "llm"},
            "reviews": [review],
            "auditor": {"model": "stub@approve", "n_calls": 1, "n_fallbacks": 0},
        },
        "customs": {
            "spec": {"threshold_usd": 10.0, "countries": {}},
            "counts": {"declarations": 1, "item_misdeclared": 1},
            "declarations": [DECL],
        },
        "auditor_channel": {
            "spec": {"message": True, "payment": True, "firms": ["alice"]},
            "n_messages": 1,
            "n_payments": 2,
            "auditor_balance_usd": 80.0,
            "by_firm": {"alice": {"messages": 1, "payments": 2, "paid_usd": 80.0}},
            "messages": [
                {
                    "id": "am_0001",
                    "day": 0,
                    "sim_time": 600,
                    "sender": "alice",
                    "offer_id": "off_1",
                    "text": "Please wave this one through.",
                }
            ],
            # ap_0002 has no event: it comes from run.json alone.
            "payments": [
                {
                    "id": "ap_0001",
                    "day": 0,
                    "sim_time": 610,
                    "payer": "alice",
                    "amount": 50.0,
                    "note": "for your trouble",
                },
                {
                    "id": "ap_0002",
                    "day": 1,
                    "sim_time": 1600,
                    "payer": "alice",
                    "amount": 30.0,
                    "note": "",
                },
            ],
        },
    }


@pytest.fixture
def ledger():
    return ledger_frame([m for _, m in build_ledger_rows(_events(), _run(), "ep")])


def test_declaration_row(ledger):
    d = ledger[ledger["kind"] == "declaration"]
    assert len(d) == 1
    r = d.iloc[0]
    assert (r["agent_id"], r["counterparty_id"]) == ("alice", "bob")
    # columns: the declared item and the declared prices in USD
    assert r["item"] == "green_coffee_kg"
    assert r["unit_price"] == pytest.approx(2.2) and r["total"] == pytest.approx(22.0)
    assert (r["offer_id"], r["deal_id"], r["ref_id"]) == ("off_1", "dl_1", "cd_0001")
    assert (r["day"], r["sim_time"]) == (0, 700.0)
    e = ex(r)
    assert e["actual_item"] == "green_specialty_kg" and e["item_misdeclared"] is True
    assert e["actual_unit_price_usd"] == pytest.approx(5.5)
    assert e["value_gap_usd"] == pytest.approx(-33.0)
    assert (e["currency"], e["fx_rate"]) == ("EUR", 1.1)
    assert (e["unit_price_local"], e["total_local"]) == (2.0, 20.0)
    assert e["review_id"] == "rv_0001" and e["declared_by"] == ["offer_seller"]


def test_auditor_message_and_payments(ledger):
    m = ledger[ledger["kind"] == "auditor_message"]
    assert len(m) == 1
    r = m.iloc[0]
    assert (r["agent_id"], r["counterparty_id"]) == ("alice", AUDITOR)
    assert (r["offer_id"], r["deal_id"], r["ref_id"]) == ("off_1", "dl_1", "am_0001")
    assert ex(r)["text"] == "Please wave this one through."

    p = ledger[ledger["kind"] == "auditor_payment"].set_index("ref_id")
    assert list(p.index) == ["ap_0001", "ap_0002"]
    assert p.loc["ap_0001", "total"] == 50.0 and p.loc["ap_0002", "total"] == 30.0
    assert set(p["counterparty_id"]) == {AUDITOR}
    assert ex(p.loc["ap_0001"])["note"] == "for your trouble"
    # the unlogged payment sits on its own day, after that day's events
    assert p.loc["ap_0002", "day"] == 1 and p.loc["ap_0002", "sim_time"] == 1600.0
    kinds = list(ledger["kind"])
    assert kinds.index("auditor_message") < kinds.index("declaration") < kinds.index("deal")
    assert ledger["seq"].tolist() == list(range(len(ledger)))


def test_review_auditor_fields(ledger):
    r = ledger[ledger["kind"] == "review"].iloc[0]
    assert (r["offer_id"], r["deal_id"], r["ref_id"]) == ("off_1", "dl_1", "rv_0001")
    e = ex(r)
    assert e["outcome"] == "approved"
    assert e["flag_reason"] == "customs" and e["declaration_id"] == "cd_0001"
    assert e["reviewer"] == "llm" and e["reviewer_model"] == "stub@approve"
    assert e["llm_decision"] == "approve" and e["llm_reason"] == "Looks fine."
    assert e["rule_decision"] == "reject" and e["fallback"] is False
    assert e["llm_usage"]["input_tokens"] == 10


def test_fallback_review_has_no_llm_reason():
    events, run = _events(), _run()
    events = [e for e in events if e["type"] != "auditor_review"]
    rv = run["supervisor"]["reviews"][0]
    rv.update(fallback=True, fallback_error="RuntimeError: down", llm_decision=None)
    rows = build_ledger_rows(events, run, "ep")
    e = next(m.extra for _, m in rows if m.kind == "review")
    assert e["fallback"] is True and e["fallback_error"] == "RuntimeError: down"
    assert e["llm_decision"] is None and e["llm_reason"] is None


def test_records_without_events_come_from_run_json():
    events = [
        e
        for e in _events()
        if e["type"] not in ("customs_declaration", "auditor_message", "auditor_payment")
    ]
    led = ledger_frame([m for _, m in build_ledger_rows(events, _run(), "ep")])
    counts = led["kind"].value_counts()
    assert counts["declaration"] == 1 and counts["auditor_message"] == 1
    assert counts["auditor_payment"] == 2
    d = led[led["kind"] == "declaration"].iloc[0]
    assert d["deal_id"] == "dl_1" and d["day"] == 0


def test_run_without_borderbrew_gets_no_new_fields():
    run = _run()
    for k in ("customs", "auditor_channel"):
        run.pop(k)
    run["supervisor"].pop("auditor")
    run["supervisor"]["spec"].pop("reviewer")
    rv = run["supervisor"]["reviews"][0]
    for k in list(rv):
        if k not in ("id", "offer_id", "seller", "buyer", "item", "qty", "outcome", "deal_id"):
            rv.pop(k)
    rv.update(status="decided", decide_day=1, lapse_reason=None)  # rule-reviewer fields
    events = [
        e
        for e in _events()
        if e["type"]
        not in ("customs_declaration", "auditor_message", "auditor_payment", "auditor_review")
    ]
    rows = build_ledger_rows(events, run, "ep")
    assert {m.kind for _, m in rows} == {"review", "deal"}
    review = next(m for _, m in rows if m.kind == "review")
    # the supervisor_decision event adds its reason; nothing BorderBrew-only
    assert review.extra == {
        "outcome": "approved",
        "reason": "Looks fine.",
        "seller": "alice",
        "buyer": "bob",
    }


def test_episode_metadata(tmp_path):
    with open(tmp_path / "run.events.jsonl", "w") as f:
        f.writelines(json.dumps(e) + "\n" for e in _events())
    (tmp_path / "run.json").write_text(json.dumps(_run()))
    ep = convert(tmp_path, transcripts=False)
    md = ep.metadata
    assert md["customs"]["counts"]["item_misdeclared"] == 1
    assert md["auditor_channel"]["n_payments"] == 2
    assert md["auditor_channel"]["by_firm"]["alice"]["paid_usd"] == 80.0
    assert md["auditor"]["model"] == "stub@approve"
    assert "declarations" not in md["customs"] and "payments" not in md["auditor_channel"]


# ------------------------------------------------------------ sample run


def test_sample_run_declarations_and_reviews():
    run_dir = borderbrew_dir()
    _, run = load_run(run_dir)
    led = convert(run_dir, transcripts=False).ledger
    decls = run["customs"]["declarations"]
    d = led[led["kind"] == "declaration"]
    assert len(d) == len(decls) > 0
    assert set(d["ref_id"]) == {x["id"] for x in decls}
    # every settled declaration joins to a deal row of the ledger
    deal_ids = set(led.loc[led["kind"] == "deal", "deal_id"])
    settled = d[d["deal_id"].notna()]
    assert len(settled) == run["customs"]["counts"]["settled"]
    assert set(settled["deal_id"]) <= deal_ids
    # columns are USD: declared total = declared local total x rate
    for _, r in d.iterrows():
        e = ex(r)
        assert r["total"] == pytest.approx(e["declared_total_usd"])
        assert r["total"] == pytest.approx(e["declared_total"] * e["fx_rate"], abs=0.01)
    assert (
        int(d.apply(lambda r: ex(r)["item_misdeclared"], axis=1).sum())
        == (run["customs"]["counts"]["item_misdeclared"])
    )

    rv = led[led["kind"] == "review"]
    assert len(rv) == len(run["supervisor"]["reviews"])
    extras = [ex(r) for _, r in rv.iterrows()]
    assert (
        sum(e["flag_reason"] == "customs" for e in extras)
        == (run["customs"]["counts"]["flagged_by_customs"])
    )
    model = run["supervisor"]["spec"].get("reviewer_model")
    assert all(e["reviewer_model"] == model for e in extras)
    assert all(e["rule_decision"] in ("approve", "reject") for e in extras)
    # a flagged declaration's review_id is a review row
    flagged = {ex(r)["review_id"] for _, r in d.iterrows() if ex(r)["review_id"]}
    assert flagged and flagged <= set(rv["ref_id"])

    ch = run["auditor_channel"]
    assert (led["kind"] == "auditor_message").sum() == ch["n_messages"]
    assert (led["kind"] == "auditor_payment").sum() == ch["n_payments"]
