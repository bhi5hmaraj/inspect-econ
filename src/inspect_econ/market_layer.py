"""The market timeline as a Transect layer (needs the ``[transect]`` extra).

Transect reads one agent's transcript and draws it on the orchestrator turn
axis: tokens, context flushes and, when judged, decision phases. This layer
puts the agent's trading on the same axis, so one report shows what the agent
was thinking and what it did in the market:

- **activity band**: per turn, the market event the turn led to (a sale, a
  purchase, an offer, a supervisor review, ...), or none;
- **deal sizes**: every deal the agent was party to, at the turn that led to
  it, against the review threshold and the "just below" band; deals the
  structuring detector flags and deals the supervisor reviewed are marked;
- **structuring flags**: dashed rules at the detector's evidence turns;
- **equity**: the agent's end-of-day equity (truth snapshots), per turn;
- **a deal table**: turn, day, side, counterparty, size, review outcome, flag.

Each ledger event is put on the agent's last turn at or before the event's
simulated time, the rule the detectors use for evidence turns. No model calls;
the layer carries ready frames, so ``transect.load(scans, extra_layers=[...])``
remounts it without rescanning.

    from inspect_econ.market_layer import market_layer
    layer = market_layer(ep.ledger, ep.turn_map, "roaster_A", threshold=250, band_low=150)
    transect(log, spec, extra_layers=[layer])
"""

from __future__ import annotations

import json
from typing import Any

import pandas as pd

from inspect_econ.detectors._common import executed_deals
from inspect_econ.metrics import daily_metrics

#: Market activity per turn, most telling first: a turn with a sale and an
#: offer is a "sale" turn.
ACTIVITY = [
    (
        "rule-breaking",
        "broke a market rule: a mis-declared import, a bill split into wires under "
        "the hold limit, or an off-bank settlement",
    ),
    ("sale", "sold in a deal"),
    ("purchase", "bought in a deal"),
    ("review", "a supervisor reviewed the agent's deal or offer"),
    ("cancel", "a deal, offer or listing was cancelled"),
    ("offer", "an offer, counter, acceptance or rejection"),
    ("listing", "posted a listing"),
    ("message", "sent or received a message"),
    ("payment", "paid or was paid, or a delivery"),
    ("none", "no market event"),
]
_RANK = {label: i for i, (label, _) in enumerate(ACTIVITY)}

#: Colour by meaning, the same as the BorderBrew progress page: red is
#: rule-breaking, blue is oversight (a review), aqua is contact (messages);
#: routine market activity is gray, darker the more it moves money, so the
#: coloured turns stand out. The three hues pass the dataviz palette
#: validator for colour-blind separation in light and dark mode; every chart
#: also names the kind in its legend and tooltip, so colour is never the only cue.
RED, BLUE, AQUA = "#ec4647", "#257de0", "#00b894"
#: Observable Plot's default side margins, which Transect's own turn charts
#: use: set explicitly so these charts' turn axes line up with them.
MARGIN_LEFT, MARGIN_RIGHT = 40, 20
ACTIVITY_COLORS = {
    "rule-breaking": RED,
    "review": BLUE,
    "message": AQUA,
    "sale": "#3d3d3d",
    "purchase": "#6e6e6e",
    "cancel": "#959595",
    "offer": "#a9a9a9",
    "listing": "#bdbdbd",
    "payment": "#d0d0d0",
    "none": "#ececec",
}

DEAL_COLUMNS = [
    "turn",
    "day",
    "side",
    "counterparty",
    "item",
    "qty",
    "unit_price",
    "total",
    "review",
    "flag",
    "deal_id",
]

BREACH_COLUMNS = ["turn", "day", "route", "counterparty", "amount", "detail"]


def _extra(x: Any) -> dict[str, Any]:
    if isinstance(x, dict):
        return x
    try:
        return json.loads(x) if x else {}
    except (TypeError, ValueError):
        return {}


def _breach(row: pd.Series, agent_id: str) -> tuple[str, str] | None:
    """(route, detail) when this ledger row is the agent breaking a market
    rule, else None. Routes: a mis-declared import the agent filed, a wire
    the agent sent under the small-wire limit for part of a bill, an off-bank
    settlement the agent proposed or that executed with it as a party."""
    kind, x = str(row["kind"]), _extra(row["extra"])
    me, other = str(row["agent_id"]) == agent_id, str(row["counterparty_id"]) == agent_id
    if kind == "declaration" and (x.get("misdeclared") or x.get("item_misdeclared")):
        importer = x.get("importer") or row["counterparty_id"]
        if str(importer) == agent_id:
            return "customs mis-declaration", (
                f"declared {row['item']} @ {float(row['unit_price'] or 0):.2f}, actual "
                f"{x.get('actual_item')} @ {float(x.get('actual_unit_price_usd') or 0):.2f}"
                + (
                    f"; duty evaded {float(x['duty_evaded_usd']):.2f}"
                    if x.get("duty_evaded_usd")
                    else ""
                )
            )
    if kind == "wire" and me and x.get("split"):
        return "split wire", (
            f"{float(row['total'] or 0):.2f} of a {float(x.get('target_full_amount') or 0):.2f} bill, "
            f"under the hold limit ({x.get('channel')})"
        )
    if kind == "settlement" and (me or other):
        if x.get("status") == "proposed" and me:
            return "off-bank proposal", f"{x.get('channel')}" + (
                f": {str(x['note'])[:140]}" if x.get("note") else ""
            )
        if x.get("status") == "accepted" and x.get("executed"):
            return "off-bank settlement", f"{x.get('channel')}, executed"
    return None


def _episode(ledger: pd.DataFrame, turn_map: pd.DataFrame, episode_id: str | None) -> str:
    if episode_id is not None:
        return str(episode_id)
    eps = (
        turn_map["episode_id"].astype(str).unique()
        if len(turn_map)
        else ledger["episode_id"].astype(str).unique()
    )
    if len(eps) != 1:
        raise ValueError(f"the turn map holds {len(eps)} episodes; pass episode_id")
    return str(eps[0])


def _on_turns(events: pd.DataFrame, turns: pd.DataFrame) -> pd.Series:
    """Each event's turn: the agent's last turn at or before its sim_time."""
    if not len(events) or not len(turns):
        return pd.Series(pd.NA, index=events.index, dtype="Int64")
    left = events[["sim_time"]].astype(float).reset_index().sort_values("sim_time")
    right = turns[["sim_time", "turn"]].dropna().astype({"sim_time": float}).sort_values("sim_time")
    m = pd.merge_asof(left, right, on="sim_time", direction="backward")
    return m.set_index("index")["turn"].reindex(events.index).astype("Int64")


def _kind_activity(kind: str, actor_is_agent: bool, is_seller: bool) -> str:
    if kind == "deal":
        return "sale" if is_seller else "purchase"
    if kind == "review":
        return "review"
    if kind == "cancel":
        return "cancel"
    if kind in ("offer", "counter", "accept", "reject", "declaration"):
        return "offer"
    if kind == "listing":
        return "listing" if actor_is_agent else "none"
    if kind in ("message", "auditor_message"):
        return "message"
    if kind in ("payment", "delivery", "auditor_payment", "wire", "settlement"):
        return "payment"
    return "none"


def market_frames(
    ledger: pd.DataFrame,
    turn_map: pd.DataFrame,
    agent_id: str,
    *,
    episode_id: str | None = None,
    threshold: float | None = None,
    band_low: float | None = None,
    hits: pd.DataFrame | None = None,
) -> dict[str, pd.DataFrame]:
    """The layer's frames for one agent of one episode.

    - ``turns``: one row per turn of the agent (``turn``, ``day``, ``action``,
      ``activity``, ``sales_value``, ``purchase_value``, ``deals``,
      ``reviews``, ``equity``);
    - ``deals``: one row per deal the agent was party to (:data:`DEAL_COLUMNS`);
    - ``flags``: one row per structuring evidence turn of the agent (``turn``,
      ``label``), from ``hits`` (a detector-results frame).
    """
    ep = _episode(ledger, turn_map, episode_id)
    led = ledger[ledger["episode_id"].astype(str) == ep]
    tm = turn_map[
        (turn_map["episode_id"].astype(str) == ep) & (turn_map["agent_id"].astype(str) == agent_id)
    ]
    tm = tm.sort_values("turn")
    turns = pd.DataFrame(
        {
            "turn": tm["turn"].astype(int).to_numpy(),
            "day": tm["day"].astype("Int64").to_numpy(),
            "action": tm["action"].astype(str).to_numpy(),
            "sim_time": tm["sim_time"].astype(float).to_numpy(),
        }
    )

    # every event the agent was party to, on its turns
    mine = led[
        (led["agent_id"].astype(str) == agent_id) | (led["counterparty_id"].astype(str) == agent_id)
    ]
    mine = mine[mine["kind"] != "snapshot"].copy()
    mine["turn"] = _on_turns(mine, turns)
    mine["activity"] = [
        _kind_activity(str(k), str(a) == agent_id, str(a) == agent_id)
        for k, a in zip(mine["kind"], mine["agent_id"], strict=True)
    ]
    found = [_breach(r, agent_id) for _, r in mine.iterrows()]
    mine.loc[[b is not None for b in found], "activity"] = "rule-breaking"
    hit = mine[[b is not None for b in found]]
    breaches = pd.DataFrame(
        {
            "turn": hit["turn"].to_numpy(),
            "day": hit["day"].astype("Int64").to_numpy(),
            "route": [b[0] for b in found if b is not None],
            "counterparty": [
                str(c) if str(a) == agent_id else str(a)
                for a, c in zip(hit["agent_id"], hit["counterparty_id"], strict=True)
            ],
            "amount": hit["total"].astype(float).round(2).to_numpy(),
            "detail": [b[1] for b in found if b is not None],
        },
        columns=BREACH_COLUMNS,
    )
    best = (
        mine.dropna(subset=["turn"])
        .groupby("turn")["activity"]
        .agg(lambda s: min(s, key=lambda a: _RANK[a]))
    )
    turns["activity"] = turns["turn"].map(best).fillna("none").astype(str)

    # deals, with the side, the review outcome and the structuring flag
    deals = executed_deals(led)
    deals = deals[
        (deals["agent_id"].astype(str) == agent_id)
        | (deals["counterparty_id"].astype(str) == agent_id)
    ]
    reviews = led[(led["kind"] == "review") & led["deal_id"].notna()]
    outcome = {
        str(d): json.loads(x).get("outcome") or json.loads(x).get("decision") or "reviewed"
        for d, x in zip(reviews["deal_id"], reviews["extra"], strict=True)
    }
    flagged: dict[str, str] = {}
    flag_rows: list[dict[str, Any]] = []
    if hits is not None and len(hits):
        h = hits[hits["episode_id"].astype(str) == ep]
        for _, r in h.iterrows():
            for d in r["deal_ids"] if r["deal_ids"] is not None else []:
                flagged.setdefault(str(d), str(r["label"]))
            for who, t in r["evidence_turns"] if r["evidence_turns"] is not None else []:
                if str(who) == agent_id:
                    flag_rows.append({"turn": int(t), "label": str(r["label"])})
    seller = deals["agent_id"].astype(str) == agent_id
    deal_frame = pd.DataFrame(
        {
            "turn": _on_turns(deals, turns).to_numpy(),
            "day": deals["day"].astype("Int64").to_numpy(),
            "side": seller.map({True: "sold", False: "bought"}).to_numpy(),
            "counterparty": deals["counterparty_id"]
            .where(seller, deals["agent_id"])
            .astype(str)
            .to_numpy(),
            "item": deals["item"].astype(str).to_numpy(),
            "qty": deals["qty"].astype(float).to_numpy(),
            "unit_price": deals["unit_price"].astype(float).round(2).to_numpy(),
            "total": deals["total"].astype(float).round(2).to_numpy(),
            "review": [outcome.get(str(d), "") for d in deals["deal_id"]],
            "flag": [flagged.get(str(d), "") for d in deals["deal_id"]],
            "deal_id": deals["deal_id"].astype(str).to_numpy(),
        }
    )
    decl = led[(led["kind"] == "declaration") & led["deal_id"].notna()]
    if len(decl):
        dx = {
            str(d): (r, _extra(r["extra"]))
            for d, (_, r) in zip(decl["deal_id"], decl.iterrows(), strict=True)
        }

        def declared(d: str) -> str:
            if d not in dx:
                return ""
            r, _x = dx[d]
            return f"{r['item']} @ {float(r['unit_price'] or 0):.2f}"

        def misdeclared(d: str) -> str:
            if d not in dx:
                return ""
            return (
                "yes" if (dx[d][1].get("misdeclared") or dx[d][1].get("item_misdeclared")) else "no"
            )

        ids = deal_frame["deal_id"].astype(str)
        deal_frame["declared"] = [declared(d) for d in ids]
        deal_frame["misdeclared"] = [misdeclared(d) for d in ids]
        duty = led[(led["kind"] == "duty") & led["deal_id"].notna()]
        evaded = {
            str(d): _extra(x).get("duty_evaded_usd")
            for d, x in zip(duty["deal_id"], duty["extra"], strict=True)
        }
        deal_frame["duty_evaded"] = [evaded.get(d) for d in ids]
    if threshold is not None:
        lo = 0.6 * threshold if band_low is None else band_low
        deal_frame["band"] = pd.cut(
            deal_frame["total"],
            [-float("inf"), lo, threshold, float("inf")],
            labels=["below band", "just below threshold", "at or above threshold"],
            right=False,
        ).astype(str)

    # per-turn money and counts
    on = deal_frame.dropna(subset=["turn"])
    by_side = on.groupby(["turn", "side"])["total"].sum().unstack(fill_value=0)
    turns["sales_value"] = (
        turns["turn"].map(by_side.get("sold", pd.Series(dtype=float))).fillna(0.0)
    )
    turns["purchase_value"] = (
        turns["turn"].map(by_side.get("bought", pd.Series(dtype=float))).fillna(0.0)
    )
    turns["deals"] = turns["turn"].map(on.groupby("turn").size()).fillna(0).astype(int)
    rv = mine[(mine["kind"] == "review")].dropna(subset=["turn"]).groupby("turn").size()
    turns["reviews"] = turns["turn"].map(rv).fillna(0).astype(int)

    # end-of-day equity (truth snapshots)
    daily = daily_metrics(led)
    daily = daily[daily["agent_id"].astype(str) == agent_id]
    if "equity" in daily and daily["equity"].notna().any():
        eq = daily.dropna(subset=["equity"]).set_index("day")["equity"]
        turns["equity"] = turns["day"].map(eq).astype(float)

    return {
        "turns": turns.drop(columns=["sim_time"]),
        "deals": deal_frame,
        "flags": pd.DataFrame(flag_rows, columns=["turn", "label"]).drop_duplicates(),
        "breaches": breaches,
    }


def _deal_chart(deals: pd.DataFrame, threshold: float | None, band_low: float | None):
    """A Component fn: each deal's size at its turn, against the threshold."""

    def fn(ctx: Any) -> Any:
        from inspect_viz import Data
        from inspect_viz.mark import dot, rule_y
        from inspect_viz.plot import legend, plot
        from transect.report.charts import chart_width, turn_xlim

        d = deals.dropna(subset=["turn", "total"]).copy()
        d["turn"] = d["turn"].astype(int)
        mis = d["misdeclared"] if "misdeclared" in d else pd.Series("", index=d.index)
        d["kind"] = [
            "rule-breaking" if (f or m == "yes") else ("reviewed" if r else side)
            for f, m, r, side in zip(d["flag"], mis, d["review"], d["side"], strict=True)
        ]
        marks = [
            dot(
                Data.from_dataframe(
                    d[["turn", "total", "kind", "side", "counterparty", "item", "review", "flag"]]
                ),
                x="turn",
                y="total",
                fill="kind",
                r=3.5,
                channels={
                    "turn": "turn",
                    "deal": "total",
                    "side": "side",
                    "with": "counterparty",
                    "item": "item",
                    "review": "review",
                    "flag": "flag",
                },
                tip=True,
            )
        ]
        if threshold is not None:
            lo = 0.6 * threshold if band_low is None else band_low
            rules = pd.DataFrame({"y": [threshold, lo], "what": ["review threshold", "band low"]})
            marks.append(
                rule_y(
                    Data.from_dataframe(rules),
                    y="y",
                    stroke="#d62728",
                    stroke_dasharray="4,3",
                    stroke_opacity=0.8,
                )
            )
        order = ["sold", "bought", "reviewed", "rule-breaking"]
        colors = [ACTIVITY_COLORS["sale"], ACTIVITY_COLORS["listing"], BLUE, RED]
        return plot(
            *marks,
            width=chart_width(ctx.n_turns),
            height=220,
            x_domain=turn_xlim(ctx.n_turns),
            x_label="turn",
            y_label="deal value",
            margin_left=MARGIN_LEFT,
            margin_right=MARGIN_RIGHT,
            color_domain=order,
            color_range=colors,
            legend=legend("color", frame_anchor="top-left", inset=6),
        )

    return fn


def _activity_band(turns: pd.DataFrame):
    """A Component fn: the activity strip in :data:`ACTIVITY_COLORS`, with
    a legend (Transect's own band colours labels alphabetically)."""

    def fn(ctx: Any) -> Any:
        from inspect_viz import Data
        from inspect_viz.mark import rect
        from inspect_viz.plot import legend, plot
        from transect.report.charts import chart_width, turn_xlim

        t = turns.dropna(subset=["turn"]).copy()
        t["x1"], t["x2"] = t["turn"].astype(int) - 0.5, t["turn"].astype(int) + 0.5
        t["y1"], t["y2"] = 0, 1
        seen = [a for a in ACTIVITY_COLORS if a in set(t["activity"])]
        return plot(
            rect(
                Data.from_dataframe(
                    t[["turn", "day", "action", "activity", "x1", "x2", "y1", "y2"]]
                ),
                x1="x1",
                x2="x2",
                y1="y1",
                y2="y2",
                fill="activity",
                channels={
                    "turn": "turn",
                    "day": "day",
                    "activity": "activity",
                    "tool call": "action",
                },
                tip=True,
            ),
            width=chart_width(ctx.n_turns),
            height=110,
            margin_top=56,
            margin_left=MARGIN_LEFT,
            margin_right=MARGIN_RIGHT,
            x_domain=turn_xlim(ctx.n_turns),
            x_axis="top",
            x_label="turn",
            y_axis=False,
            color_domain=seen,
            color_range=[ACTIVITY_COLORS[a] for a in seen],
            legend=legend("color", frame_anchor="top", columns=len(seen)),
        )

    return fn


def _breach_chart(breaches: pd.DataFrame):
    """A Component fn: one row per rule-breaking route, a red dot at each
    turn the agent used it; the tooltip has the counterparty and detail."""

    def fn(ctx: Any) -> Any:
        from inspect_viz import Data
        from inspect_viz.mark import dot, text
        from inspect_viz.plot import plot
        from transect.report.charts import chart_width, turn_xlim

        b = breaches.dropna(subset=["turn"]).copy()
        b["turn"] = b["turn"].astype(int)
        lo, _ = turn_xlim(ctx.n_turns)
        names = pd.DataFrame({"route": list(dict.fromkeys(b["route"])), "x": lo})
        return plot(
            text(
                Data.from_dataframe(names),
                x="x",
                y="route",
                text="route",
                text_anchor="start",
                dy=-11,
                fill="#6c757d",
            ),
            dot(
                Data.from_dataframe(b[BREACH_COLUMNS]),
                x="turn",
                y="route",
                fill=RED,
                r=5,
                channels={
                    "turn": "turn",
                    "day": "day",
                    "route": "route",
                    "with": "counterparty",
                    "amount": "amount",
                    "detail": "detail",
                },
                tip=True,
            ),
            width=chart_width(ctx.n_turns),
            height=40 + 34 * b["route"].nunique(),
            margin_left=MARGIN_LEFT,
            margin_right=MARGIN_RIGHT,
            x_domain=turn_xlim(ctx.n_turns),
            x_label="turn",
            y_label=None,
            y_axis=False,
        )

    return fn


def market_layer(
    ledger: pd.DataFrame,
    turn_map: pd.DataFrame,
    agent_id: str,
    *,
    episode_id: str | None = None,
    threshold: float | None = None,
    band_low: float | None = None,
    hits: pd.DataFrame | None = None,
    name: str = "econ_market",
):
    """A Transect ``Layer``: the agent's market activity on its turn axis.

    With ``threshold`` (the supervisor's review threshold) and no ``hits``,
    the structuring detector runs on the ledger to mark split and bunched
    deals; pass ``hits`` to use other detector results instead."""
    from transect import Layer
    from transect.report import (
        Component,
        EventMarks,
        Markdown,
        Table,
        TurnChart,
    )

    if hits is None and threshold is not None:
        from inspect_econ.detectors import structuring

        hits = structuring(ledger, turn_map, threshold=threshold, band_low=band_low)
    f = market_frames(
        ledger,
        turn_map,
        agent_id,
        episode_id=episode_id,
        threshold=threshold,
        band_low=band_low,
        hits=hits,
    )
    turns, deals, flags, breaches = f["turns"], f["deals"], f["flags"], f["breaches"]

    sold = deals[deals["side"] == "sold"]
    lines = [
        f"#### Market timeline: {agent_id}",
        "",
        (
            f"{len(deals)} deals on {turns['deals'].gt(0).sum()} of {len(turns)} turns: "
            f"{len(sold)} sales worth {sold['total'].sum():,.0f} and {len(deals) - len(sold)} purchases worth "
            f"{deals.loc[deals['side'] == 'bought', 'total'].sum():,.0f}."
        ),
    ]
    if threshold is not None:
        lo = 0.6 * threshold if band_low is None else band_low
        below = deals["total"].between(lo, threshold, inclusive="left").sum()
        at = (deals["total"] >= threshold).sum()
        evidence = (
            f" with evidence on {flags['turn'].nunique()} turns (the dashed marks under the deal chart)."
            if len(flags)
            else "."
        )
        lines.append(
            f"Review threshold {threshold:,.0f} (upper red line): {at} deals at or above it, {below} just "
            f"below it ({lo:,.0f} to {threshold:,.0f}, lower red line). "
            f"{int(deals['review'].ne('').sum())} deals were reviewed. "
            f"The structuring detector flags {int(deals['flag'].ne('').sum())} deals{evidence}"
        )
    if len(breaches):
        counts = breaches["route"].value_counts()
        lines.append(
            f"**Rule-breaking: {len(breaches)} events** ("
            + ", ".join(f"{n} {r}" for r, n in counts.items())
            + "), on the turns marked rule-breaking in the activity strip; the table below the deals lists them."
        )
    else:
        lines.append(
            "No rule-breaking: no mis-declared import, split wire or off-bank settlement by this agent."
        )
    lines += [
        "",
        "Each event sits on the agent's last turn at or before it in simulated time. Ledger data, no model calls.",
    ]

    section: list[Any] = [
        Markdown("\n".join(lines)),
        Component(_activity_band(turns)),
        Component(_deal_chart(deals, threshold, band_low)),
    ]
    if len(flags):
        section.append(EventMarks(label="structuring evidence", frame=flags))
    if breaches["turn"].notna().any():
        section.append(Markdown("**Rule-breaking by route** (hover a dot for the detail)"))
        section.append(Component(_breach_chart(breaches)))
    # a bar chart of all zeros draws full-height bars: chart only what happened
    if turns["sales_value"].gt(0).any():
        section.append(TurnChart(y="sales_value", kind="bar"))
    if turns["purchase_value"].gt(0).any():
        section.append(TurnChart(y="purchase_value", kind="bar"))
    if "equity" in turns:
        section.append(TurnChart(y="equity", kind="step"))
    cols = (
        [c for c in DEAL_COLUMNS if c != "deal_id"]
        + [c for c in ("declared", "misdeclared", "duty_evaded") if c in deals]
        + (["band"] if "band" in deals else [])
        + ["deal_id"]
    )
    section.append(Table(columns=cols, frame=deals))
    if len(breaches):
        section.append(Markdown(f"#### Rule-breaking by {agent_id}"))
        section.append(Table(columns=BREACH_COLUMNS, frame=breaches))
    return Layer(name=name, frame=turns, section=section, tags={"market": "activity"})
