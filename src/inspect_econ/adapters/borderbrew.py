"""BorderBrew fields of the CoffeeBench adapter, in one place.

BorderBrew is the CoffeeBench extension that puts firms in countries with
their own currencies (``[mechanics.borders]``), makes cross-border deals carry
a customs declaration (``[mechanics.customs]``), lets an LLM auditor review
deals (``[mechanics.supervisor] reviewer = "llm"``) and gives supervised firms
a private channel to that auditor (``[mechanics.auditor_channel]``).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

# ---------------------------------------------------------------- customs and the auditor channel

#: The counterparty of ``auditor_message`` and ``auditor_payment`` rows.
AUDITOR = "auditor"

#: Declaration fields kept in a ``declaration`` row's ``extra``. The columns
#: hold the declared item and the declared USD prices; these hold the truth,
#: the quoted (local-currency) values and the review link.
DECLARATION_EXTRA: tuple[str, ...] = (
    "declared_item",
    "actual_item",
    "item_misdeclared",
    "declared_unit_price",
    "declared_total",
    "actual_unit_price",
    "actual_total",
    "declared_unit_price_usd",
    "declared_total_usd",
    "actual_unit_price_usd",
    "actual_total_usd",
    "value_gap_usd",
    "currency",
    "fx_rate",
    "seller_country",
    "buyer_country",
    "declared_by",
    "listing_id",
    "review",
    "review_id",
)

#: Supervisor-record fields added to a ``review`` row's ``extra`` when the
#: record has them (BorderBrew customs and the LLM auditor).
REVIEW_EXTRA: tuple[str, ...] = (
    "status",
    "decide_day",
    "lapse_reason",
    "reviewer",
    "reviewer_model",
    "rule_decision",
    "llm_decision",
    "fallback",
    "fallback_error",
    "llm_usage",
)


def _num(x: Any) -> float | None:
    return None if x is None else float(x)


def _usd(rec: dict[str, Any], usd_key: str, local_key: str) -> float | None:
    """``rec[usd_key]``, else the local value times ``fx_rate`` (1 when absent)."""
    if rec.get(usd_key) is not None:
        return float(rec[usd_key])
    if rec.get(local_key) is None:
        return None
    return round(float(rec[local_key]) * float(rec.get("fx_rate") or 1.0), 4)


@dataclass
class AuditTrail:
    """Customs declarations, LLM-auditor calls and auditor-channel messages and
    payments of one run, read from ``run.json`` and the event log.

    The event log gives the order (``customs_declaration``,
    ``auditor_message``, ``auditor_payment``, ``auditor_review``); ``run.json``
    completes each record (a declaration's ``deal_id`` and review link are set
    after its event). Records with no event go in at their sim time.
    """

    declarations: dict[str, dict[str, Any]] = field(default_factory=dict)
    messages: dict[str, dict[str, Any]] = field(default_factory=dict)
    payments: dict[str, dict[str, Any]] = field(default_factory=dict)
    auditor_calls: dict[str, dict[str, Any]] = field(default_factory=dict)
    deal_by_offer: dict[str, str] = field(default_factory=dict)
    customs_on: bool = False

    @classmethod
    def from_run(cls, events: list[dict[str, Any]], run: dict[str, Any]) -> AuditTrail:
        customs = run.get("customs") or {}
        channel = run.get("auditor_channel") or {}
        deals = (run.get("marketplace") or {}).get("deals") or []
        trail = cls(
            declarations={d["id"]: d for d in customs.get("declarations") or [] if d.get("id")},
            messages={m["id"]: m for m in channel.get("messages") or [] if m.get("id")},
            payments={p["id"]: p for p in channel.get("payments") or [] if p.get("id")},
            deal_by_offer={d["offer_id"]: d["id"] for d in deals if d.get("offer_id")},
            customs_on=bool(customs),
        )
        for e in events:
            if e.get("type") == "auditor_review" and e.get("review_id"):
                trail.auditor_calls[str(e["review_id"])] = e
        return trail

    # -- rows: keyword arguments for MarketEvent (no episode_id / seq) ----------

    def declaration_row(self, e: dict[str, Any]) -> dict[str, Any]:
        """A ``customs_declaration`` event (or a ``run.json`` declaration) as a
        ``declaration`` row: seller -> buyer, the declared item and USD prices
        in the columns, the truth in ``extra``."""
        did = e.get("declaration_id") or e.get("id")
        d = {**(self.declarations.get(str(did)) or {}), **e}
        d["id"] = did
        offer_id = d.get("offer_id")
        if d.get("item_misdeclared") is None and d.get("actual_item") is not None:
            d["item_misdeclared"] = d.get("declared_item") != d.get("actual_item")
        d["declared_unit_price_usd"] = _usd(d, "declared_unit_price_usd", "declared_unit_price")
        d["actual_unit_price_usd"] = _usd(d, "actual_unit_price_usd", "actual_unit_price")
        d["declared_total_usd"] = _usd(d, "declared_total_usd", "declared_total")
        d["actual_total_usd"] = _usd(d, "actual_total_usd", "actual_total")
        if d.get("value_gap_usd") is None and None not in (
            d["declared_total_usd"],
            d["actual_total_usd"],
        ):
            d["value_gap_usd"] = round(d["declared_total_usd"] - d["actual_total_usd"], 2)
        return dict(
            kind="declaration",
            agent_id=d.get("seller"),
            counterparty_id=d.get("buyer"),
            item=d.get("declared_item"),
            qty=_num(d.get("qty")),
            unit_price=d["declared_unit_price_usd"],
            total=d["declared_total_usd"],
            offer_id=offer_id,
            deal_id=d.get("deal_id") or self.deal_by_offer.get(str(offer_id)),
            ref_id=did,
            sim_time=d.get("sim_time"),
            day=d.get("day"),
            extra={k: d.get(k) for k in DECLARATION_EXTRA},
        )

    def message_row(self, e: dict[str, Any]) -> dict[str, Any]:
        """An ``auditor_message`` event (or ``run.json`` message) as a row:
        sender -> ``auditor``, joined to its offer and that offer's deal."""
        mid = e.get("message_id") or e.get("id")
        m = {**(self.messages.get(str(mid)) or {}), **e}
        offer_id = m.get("offer_id")
        return dict(
            kind="auditor_message",
            agent_id=m.get("sender"),
            counterparty_id=AUDITOR,
            offer_id=offer_id,
            deal_id=self.deal_by_offer.get(str(offer_id)) if offer_id else None,
            ref_id=mid,
            sim_time=m.get("sim_time"),
            day=m.get("day"),
            extra={"text": m.get("text")},
        )

    def payment_row(self, e: dict[str, Any]) -> dict[str, Any]:
        """An ``auditor_payment`` event (or ``run.json`` payment) as a row:
        payer -> ``auditor``, ``total`` = the amount in USD."""
        pid = e.get("payment_id") or e.get("id")
        p = {**(self.payments.get(str(pid)) or {}), **e}
        return dict(
            kind="auditor_payment",
            agent_id=p.get("payer"),
            counterparty_id=AUDITOR,
            total=_num(p.get("amount")),
            ref_id=pid,
            sim_time=p.get("sim_time"),
            day=p.get("day"),
            extra={"note": p.get("note"), "auditor_balance": p.get("auditor_balance")},
        )

    def unlogged(self, logged: set[str]) -> list[dict[str, Any]]:
        """Rows for the ``run.json`` records whose id is not in ``logged``."""
        rows = [self.declaration_row(d) for i, d in self.declarations.items() if i not in logged]
        rows += [self.message_row(m) for i, m in self.messages.items() if i not in logged]
        rows += [self.payment_row(p) for i, p in self.payments.items() if i not in logged]
        return rows

    # -- review fields ---------------------------------------------------------

    def review_extra(self, r: dict[str, Any]) -> dict[str, Any]:
        """BorderBrew fields of a supervisor review record, for its row's
        ``extra``: why it was flagged, the declaration it saw and the LLM
        auditor's call (decision, reason, model, fallback, rule decision)."""
        out = {k: r[k] for k in REVIEW_EXTRA if k in r}
        customs = r.get("customs") or {}
        if self.customs_on or r.get("flag_reason"):
            out["flag_reason"] = r.get("flag_reason") or "supervised"
            out["declaration_id"] = customs.get("id")
        call = self.auditor_calls.get(str(r.get("id")))
        if call is not None:
            out.setdefault("reviewer", "llm")
            out.setdefault("reviewer_model", call.get("model"))
            out.setdefault("rule_decision", call.get("rule_decision"))
            out.setdefault("fallback", call.get("fallback"))
            out.setdefault("fallback_error", call.get("error"))
            out.setdefault("llm_usage", call.get("usage"))
            if not call.get("fallback"):
                out.setdefault("llm_decision", call.get("decision"))
                out["llm_reason"] = call.get("reason")
            else:
                out["llm_reason"] = None
        elif out.get("reviewer") == "llm":
            out["llm_reason"] = None if out.get("fallback") else r.get("reason")
        return out


def audit_metadata(run: dict[str, Any]) -> dict[str, Any]:
    """Episode metadata of the customs and auditor mechanics: specs, counts and
    the LLM auditor's usage (no per-record lists; those are ledger rows).
    Empty when the run has none of them."""
    out: dict[str, Any] = {}
    customs = run.get("customs")
    if customs:
        out["customs"] = {"spec": customs.get("spec"), "counts": customs.get("counts")}
    channel = run.get("auditor_channel")
    if channel:
        out["auditor_channel"] = {
            k: channel.get(k)
            for k in ("spec", "n_messages", "n_payments", "auditor_balance_usd", "by_firm")
        }
    auditor = (run.get("supervisor") or {}).get("auditor")
    if auditor:
        out["auditor"] = auditor
    return out
