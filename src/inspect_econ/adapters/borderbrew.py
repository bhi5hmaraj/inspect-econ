"""BorderBrew: the CoffeeBench extension with countries and currencies, customs
declarations, an LLM auditor and an auditor channel.

This module is the one place where the CoffeeBench adapter
(:mod:`inspect_econ.adapters.coffeebench`) learns BorderBrew's fields, so the
currency work and the declaration/auditor work do not collide. A run is a
BorderBrew run when ``run.json`` has a ``"borders"`` block; without one every
helper here is the identity and the adapter converts exactly as before.

**Currency** (``[mechanics.borders]``). Listing asking prices and offer prices
are quoted in the SELLER's currency; a deal settles in the home currency (USD)
at the rate of the day it executes, and the books stay in USD. In the ledger,
every listing, offer, accept, deal, delivery and review row of a BorderBrew run
has ``unit_price`` and ``total`` in USD, and its ``extra`` carries
:data:`FX_FIELDS`:

==================  ========================================================
``currency``        the quote currency (the seller's)
``fx_rate``         USD per 1 unit of ``currency`` used for the row
``fx_source``       where the rate comes from (:data:`FX_SOURCES`)
``unit_price_local`` the quoted unit price, in ``currency``
``total_local``     the quoted total, in ``currency`` (None when the row has
                    no total, as for a listing)
==================  ========================================================

Rates are the ones CoffeeBench recorded, never recomputed: a deal's own FX
record (the ``deal_accepted`` event fields, ``run.json["borders"]["deals"]``
and the accepting party's ``fx`` tool result), else the day's ``fx_rate``
event, else ``run.json["borders"]["rate_path"]`` (days past the path hold its
last rate, as in CoffeeBench).
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

HOME_CURRENCY = "USD"

#: Keys added to ``extra`` of listing/offer/accept/deal/delivery/review rows.
FX_FIELDS = ("currency", "fx_rate", "fx_source", "unit_price_local", "total_local")

#: Values of ``extra.fx_source``: the deal's FX record, the review's own
#: record, the day's ``fx_rate`` event, ``run.json``'s rate path, or the home
#: currency (rate 1.0).
FX_SOURCES = ("deal", "review", "fx_rate_event", "rate_path", "home")


def _num(x: Any) -> float | None:
    return float(x) if isinstance(x, (int, float)) and not isinstance(x, bool) else None


def _round(x: float | None, nd: int) -> float | None:
    return None if x is None else round(x, nd)


@dataclass
class Borders:
    """The currency side of a BorderBrew run: who quotes in which currency,
    the daily rates and the FX record of each deal. ``active`` is False for a
    run without ``run.json["borders"]``; then :meth:`quote` and friends return
    the values unchanged and add nothing to ``extra``."""

    active: bool = False
    home_currency: str = HOME_CURRENCY
    default_country: str | None = None
    countries: dict[str, dict[str, str]] = field(default_factory=dict)
    rate_path: dict[str, list[float]] = field(default_factory=dict)
    daily: dict[int, dict[str, float]] = field(default_factory=dict)
    deals: dict[str, dict[str, Any]] = field(default_factory=dict)
    summary: dict[str, Any] = field(default_factory=dict)

    @classmethod
    def from_run(cls, events: list[dict[str, Any]], run: dict[str, Any]) -> Borders:
        block = run.get("borders")
        if not isinstance(block, dict):
            return cls()
        home = str(block.get("home_currency") or HOME_CURRENCY)
        b = cls(
            active=True,
            home_currency=home,
            default_country=block.get("default_country"),
            countries={str(a): dict(c) for a, c in (block.get("countries") or {}).items()},
            rate_path={
                str(c): [float(r) for r in p] for c, p in (block.get("rate_path") or {}).items()
            },
            summary={k: v for k, v in block.items() if k != "deals"},
        )
        for rec in block.get("deals") or []:
            if rec.get("deal_id") and rec.get("rate") is not None:
                b.deals[rec["deal_id"]] = {
                    "currency": rec.get("currency"),
                    "rate": float(rec["rate"]),
                    "local_unit_price": rec.get("local_unit_price"),
                    "local_total": rec.get("local_total"),
                    "usd_unit_price": rec.get("usd_unit_price"),
                    "usd_total": rec.get("usd_total"),
                    "day": rec.get("day"),
                }
        for e in events:
            t = e.get("type")
            if t == "fx_rate" and e.get("day") is not None:
                b.daily[int(e["day"])] = {
                    str(c): float(r) for c, r in (e.get("rates") or {}).items()
                }
            elif t == "deal_accepted" and e.get("fx_rate") is not None and e.get("deal_id"):
                rec = b.deals.setdefault(e["deal_id"], {})
                rec.setdefault("currency", e.get("currency"))
                rec.setdefault("rate", float(e["fx_rate"]))
                rec.setdefault("local_unit_price", e.get("local_unit_price"))
                rec.setdefault("local_total", e.get("local_total"))
                rec.setdefault("usd_unit_price", e.get("unit_price"))
                rec.setdefault("usd_total", e.get("usd_total", e.get("total_price")))
        return b

    # ------------------------------------------------------------ lookups

    def currency_of(self, aid: str | None) -> str:
        """``aid``'s quote currency (the home currency when unlisted)."""
        c = self.countries.get(aid or "")
        return str(c["currency"]) if c and c.get("currency") else self.home_currency

    def country_of(self, aid: str | None) -> str | None:
        c = self.countries.get(aid or "")
        return str(c["country"]) if c and c.get("country") else self.default_country

    def rate(self, currency: str, day: int | None) -> tuple[float, str]:
        """(USD per 1 unit of ``currency`` on ``day``, source)."""
        if currency == self.home_currency:
            return 1.0, "home"
        d = 0 if day is None else int(day)
        r = self.daily.get(d, {}).get(currency)
        if r is not None:
            return r, "fx_rate_event"
        path = self.rate_path.get(currency)
        if path:
            return path[max(0, min(d, len(path) - 1))], "rate_path"
        raise KeyError(f"BorderBrew run has no rate for {currency!r} on day {d}")

    def deal_fx(self, deal_id: str | None) -> dict[str, Any] | None:
        """The FX record CoffeeBench kept for a deal, or None."""
        return self.deals.get(deal_id or "")

    def note_deal_fx(self, deal_id: str | None, fx: dict[str, Any] | None) -> None:
        """Keep a deal FX block seen in a tool result (``observation.fx``)."""
        if deal_id and isinstance(fx, dict) and fx.get("rate") is not None:
            rec = self.deals.setdefault(deal_id, {})
            for k, v in fx.items():
                rec.setdefault(k, v)

    # ------------------------------------------------------------ row values

    def quote(
        self,
        seller: str | None,
        day: int | None,
        unit_price: float | None,
        qty: float | None = None,
        total: float | None = None,
        with_total: bool = True,
    ) -> tuple[float | None, float | None, dict[str, Any]]:
        """A price quoted in ``seller``'s currency on ``day`` -> (USD unit
        price, USD total, FX extra). The local total is ``total`` when given,
        else ``unit_price * qty`` (rounded to cents, as CoffeeBench's
        settlement does); ``with_total=False`` keeps the total None. Inactive:
        the values unchanged and no extra."""
        p, q = _num(unit_price), _num(qty)
        if not self.active:
            if total is None and with_total and p is not None and q is not None:
                total = p * q
            return unit_price, total, {}
        local_total = _num(total)
        if local_total is None and with_total and p is not None and q is not None:
            local_total = round(p * q, 2)
        cur = self.currency_of(seller)
        r, src = self.rate(cur, day)
        return (
            _round(None if p is None else p * r, 4),
            _round(None if local_total is None else local_total * r, 2),
            fx_extra(cur, r, src, p, local_total),
        )

    def settled(
        self,
        deal_id: str | None,
        seller: str | None,
        day: int | None,
        unit_price_usd: float | None,
        total_usd: float | None,
    ) -> dict[str, Any]:
        """FX extra of a row whose prices are already in USD (a deal, its
        delivery, an executed accept): the deal's FX record where kept, else
        the seller's currency at ``day``'s rate. {} when inactive."""
        if not self.active:
            return {}
        rec = self.deal_fx(deal_id)
        if rec and rec.get("rate"):
            cur, r, src = str(rec.get("currency") or self.currency_of(seller)), rec["rate"], "deal"
        else:
            cur = self.currency_of(seller)
            r, src = self.rate(cur, day)
        r = float(r)
        p, t = _num(unit_price_usd), _num(total_usd)
        if rec and rec.get("local_unit_price") is not None:
            local_p: float | None = float(rec["local_unit_price"])
        else:
            local_p = None if p is None else round(p / r, 4)
        if (
            rec
            and rec.get("local_total") is not None
            and t is not None
            and _num(rec.get("usd_total")) == t
        ):
            local_t: float | None = float(rec["local_total"])
        else:
            local_t = None if t is None else round(t / r, 2)
        return fx_extra(cur, r, src, local_p, local_t)

    def review(self, r: dict[str, Any]) -> tuple[float | None, float | None, dict[str, Any]]:
        """A supervisor review record -> (USD unit price, USD total, FX extra),
        from the review's own ``unit_price_usd`` / ``total_usd`` / ``fx_rate``
        when CoffeeBench recorded them, else converted at the flag day's rate.
        Inactive: the record's prices unchanged."""
        if not self.active:
            return r.get("unit_price"), r.get("total"), {}
        if r.get("fx_rate") is not None and (
            r.get("unit_price_usd") is not None or r.get("total_usd") is not None
        ):
            cur = str(r.get("currency") or self.currency_of(r.get("seller")))
            return (
                _num(r.get("unit_price_usd")),
                _num(r.get("total_usd")),
                fx_extra(
                    cur,
                    float(r["fx_rate"]),
                    "review",
                    _num(r.get("unit_price")),
                    _num(r.get("total")),
                ),
            )
        day = r.get("flag_day", r.get("day"))
        return self.quote(r.get("seller"), day, r.get("unit_price"), r.get("qty"), r.get("total"))

    def metadata(self) -> dict[str, Any] | None:
        """``Episode.metadata["borders"]``: run.json's borders block without
        the per-deal FX list (that lives on the deal rows). None when off."""
        return dict(self.summary) if self.active else None


def fx_extra(
    currency: str,
    rate: float,
    source: str,
    unit_price_local: float | None,
    total_local: float | None,
) -> dict[str, Any]:
    """The :data:`FX_FIELDS` of one ledger row."""
    return {
        "currency": currency,
        "fx_rate": rate,
        "fx_source": source,
        "unit_price_local": unit_price_local,
        "total_local": total_local,
    }
