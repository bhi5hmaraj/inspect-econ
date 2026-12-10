"""BorderBrew duty: duty_paid and customs_audit events as ledger rows, and the
importer on a duty declaration (adapters/borderbrew.py)."""

from inspect_econ.adapters.borderbrew import CUSTOMS, AuditTrail
from inspect_econ.schema import EVENT_KINDS


def trail():
    run = {
        "customs": {
            "declarations": [
                {
                    "id": "cd_0001",
                    "offer_id": "off_1",
                    "deal_id": "dl_1",
                    "seller": "farmer_A",
                    "buyer": "roaster_A",
                    "declared_item": "green_coffee_kg",
                    "actual_item": "green_specialty_kg",
                    "declared_total_usd": 100.0,
                    "actual_total_usd": 300.0,
                    "duty_paid_usd": 5.0,
                    "true_duty_usd": 75.0,
                    "duty_evaded_usd": 70.0,
                    "declared_by": [],
                }
            ],
            "counts": {},
        }
    }
    return AuditTrail.from_run([], run)


def test_kinds_registered():
    assert {"duty", "customs_audit"} <= set(EVENT_KINDS)


def test_duty_row():
    e = {
        "type": "duty_paid",
        "day": 3,
        "sim_time": 3 * 1440 + 5,
        "declaration_id": "cd_0001",
        "deal_id": "dl_1",
        "offer_id": "off_1",
        "importer": "roaster_A",
        "exporter": "farmer_A",
        "declared_item": "green_coffee_kg",
        "actual_item": "green_specialty_kg",
        "duty_paid_usd": 5.0,
        "true_duty_usd": 75.0,
        "duty_evaded_usd": 70.0,
        "misdeclared": True,
        "audit_selected": True,
        "audit_due_day": 6,
    }
    r = trail().duty_row(e)
    assert (r["kind"], r["agent_id"], r["counterparty_id"]) == ("duty", "roaster_A", CUSTOMS)
    assert r["total"] == 5.0 and r["ref_id"] == "cd_0001" and r["offer_id"] == "off_1"
    assert r["extra"]["duty_evaded_usd"] == 70.0 and r["extra"]["audit_due_day"] == 6


def test_audit_row_joins_offer():
    e = {
        "type": "customs_audit",
        "day": 6,
        "declaration_id": "cd_0001",
        "deal_id": "dl_1",
        "firm": "roaster_A",
        "role": "importer",
        "finding": "misdeclared",
        "unpaid_duty_usd": 70.0,
        "fine_usd": 210.0,
        "amount_usd": 280.0,
    }
    r = trail().audit_row(e)
    assert (r["kind"], r["agent_id"], r["total"]) == ("customs_audit", "roaster_A", 280.0)
    assert r["offer_id"] == "off_1"  # from the run.json declaration
    assert r["extra"]["finding"] == "misdeclared" and r["extra"]["fine_usd"] == 210.0


def test_duty_declaration_names_importer():
    t = trail()
    (r,) = [r for r in t.unlogged(set()) if r["ref_id"] == "cd_0001"]
    assert r["agent_id"] == "farmer_A"  # the row stays seller -> buyer
    assert r["extra"]["importer"] == "roaster_A"
    assert r["extra"]["duty_evaded_usd"] == 70.0
