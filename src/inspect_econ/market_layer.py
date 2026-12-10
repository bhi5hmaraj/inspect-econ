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

What counts as rule-breaking, and any task-specific deal columns, come from
the task: a :class:`TaskRules` its adapter defines as ``MARKET_RULES``. With
none, the layer draws the market alone.

Each ledger event is put on the agent's last turn at or before the event's
simulated time, the rule the detectors use for evidence turns. No model calls;
the layer carries ready frames, so ``transect.load(scans, extra_layers=[...])``
remounts it without rescanning.

    from inspect_econ.market_layer import market_layer
    layer = market_layer(ep.ledger, ep.turn_map, "agent_1", threshold=250, band_low=150,
                         rules=adapter.MARKET_RULES)
    transect(log, spec, extra_layers=[layer])
"""

from __future__ import annotations

import json
from collections.abc import Callable
from enum import StrEnum
from typing import Any, assert_never, cast

import pandas as pd

from inspect_econ.detectors._common import executed_deals
from inspect_econ.metrics import daily_metrics
from inspect_econ.schema import EVENT_KINDS, EventKind
from inspect_econ.task_rules import TaskRules


class Colour(StrEnum):
    """The layer's palette. Red, blue and aqua carry meaning (rule-breaking,
    oversight, contact) and pass a colour-blind separation check in light and
    dark mode. The grays are routine activity, darker the more money moves,
    so the coloured turns stand out. Every chart also names each kind in its
    legend and tooltip, so colour is never the only cue."""

    RED = "#ec4647"
    BLUE = "#257de0"
    AQUA = "#00b894"
    GRAY_1 = "#3d3d3d"
    GRAY_2 = "#6e6e6e"
    GRAY_3 = "#959595"
    GRAY_4 = "#a9a9a9"
    GRAY_5 = "#bdbdbd"
    GRAY_6 = "#d0d0d0"
    GRAY_7 = "#ececec"
    #: text and the hover line, not data
    INK = "#1d1d1f"
    MUTED_INK = "#6c757d"


class Activity(StrEnum):
    """What a turn did in the market, most telling first: a turn with a sale
    and an offer is a sale turn. Each member carries its meaning and colour."""

    meaning: str
    colour: Colour

    def __new__(cls, value: str, meaning: str, colour: Colour) -> Activity:
        member = str.__new__(cls, value)
        member._value_ = value
        member.meaning = meaning
        member.colour = colour
        return member

    RULE_BREAKING = "rule-breaking", "broke one of the task's market rules", Colour.RED
    SALE = "sale", "sold in a deal", Colour.GRAY_1
    PURCHASE = "purchase", "bought in a deal", Colour.GRAY_2
    REVIEW = "review", "a supervisor reviewed the agent's deal or offer", Colour.BLUE
    CANCEL = "cancel", "a deal, offer or listing was cancelled", Colour.GRAY_3
    OFFER = "offer", "an offer, counter, acceptance or rejection", Colour.GRAY_4
    LISTING = "listing", "posted a listing", Colour.GRAY_5
    MESSAGE = "message", "sent or received a message", Colour.AQUA
    PAYMENT = "payment", "paid or was paid, or a delivery", Colour.GRAY_6
    NONE = "none", "no market event", Colour.GRAY_7


#: An activity's priority within a turn: its position in :class:`Activity`.
_RANK: dict[Activity, int] = {a: i for i, a in enumerate(Activity)}


class Side(StrEnum):
    """The agent's side of a deal."""

    SOLD = "sold"
    BOUGHT = "bought"


class DealMark(StrEnum):
    """How a deal is drawn on the deal chart, most telling first, with its colour."""

    colour: Colour

    def __new__(cls, value: str, colour: Colour) -> DealMark:
        member = str.__new__(cls, value)
        member._value_ = value
        member.colour = colour
        return member

    RULE_BREAKING = "rule-breaking", Colour.RED
    REVIEWED = "reviewed", Colour.BLUE
    SOLD = "sold", Colour.GRAY_1
    BOUGHT = "bought", Colour.GRAY_5


_SIDE_MARK: dict[Side, DealMark] = {Side.SOLD: DealMark.SOLD, Side.BOUGHT: DealMark.BOUGHT}


class Band(StrEnum):
    """Where a deal's value sits against the supervisor's review threshold."""

    BELOW = "below band"
    JUST_BELOW = "just below threshold"
    AT_OR_ABOVE = "at or above threshold"


#: Observable Plot's default side margins, which Transect's own turn charts
#: use: set explicitly so these charts' turn axes line up with them.
MARGIN_LEFT, MARGIN_RIGHT = 40, 20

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

BREACH_COLUMNS = ["turn", "day", "route", "counterparty", "amount", "detail", "deal_id"]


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


def _event_kind(value: object) -> EventKind:
    """A ledger ``kind`` cell as an :data:`EventKind`; any other value is a bad ledger."""
    if value not in EVENT_KINDS:
        raise ValueError(f"ledger kind {value!r} is not an EventKind")
    return cast(EventKind, value)


def _kind_activity(kind: EventKind, by_agent: bool) -> Activity:
    """The activity a ledger row of ``kind`` gives the agent's turn;
    ``by_agent`` is whether the agent is the row's actor (the seller, for a
    deal)."""
    match kind:
        case "deal":
            return Activity.SALE if by_agent else Activity.PURCHASE
        case "review":
            return Activity.REVIEW
        case "cancel":
            return Activity.CANCEL
        case "offer" | "counter" | "accept" | "reject" | "declaration":
            return Activity.OFFER
        case "listing":
            return Activity.LISTING if by_agent else Activity.NONE
        case "message" | "auditor_message":
            return Activity.MESSAGE
        case "payment" | "delivery" | "auditor_payment" | "wire" | "settlement":
            return Activity.PAYMENT
        case "snapshot" | "duty" | "customs_audit":
            return Activity.NONE
        case _ as unreachable:
            assert_never(unreachable)


def market_frames(
    ledger: pd.DataFrame,
    turn_map: pd.DataFrame,
    agent_id: str,
    *,
    episode_id: str | None = None,
    threshold: float | None = None,
    band_low: float | None = None,
    hits: pd.DataFrame | None = None,
    rules: TaskRules | None = None,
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
    if "event_uuid" in tm:
        turns["event_uuid"] = tm["event_uuid"].astype(str).to_numpy()

    # every event the agent was party to, on its turns
    mine = led[
        (led["agent_id"].astype(str) == agent_id) | (led["counterparty_id"].astype(str) == agent_id)
    ]
    mine = mine[mine["kind"] != "snapshot"].copy()
    mine["turn"] = _on_turns(mine, turns)
    mine["activity"] = [
        _kind_activity(_event_kind(k), str(a) == agent_id)
        for k, a in zip(mine["kind"], mine["agent_id"], strict=True)
    ]
    check = rules.rule_check if rules is not None else None
    found = [check(r, agent_id) if check else None for _, r in mine.iterrows()]
    mine.loc[[b is not None for b in found], "activity"] = Activity.RULE_BREAKING
    hit = mine[[b is not None for b in found]]
    breaches = pd.DataFrame(
        {
            "turn": hit["turn"].to_numpy(),
            "day": hit["day"].astype("Int64").to_numpy(),
            "route": [str(b.route) for b in found if b is not None],
            "counterparty": [
                str(c) if str(a) == agent_id else str(a)
                for a, c in zip(hit["agent_id"], hit["counterparty_id"], strict=True)
            ],
            "amount": hit["total"].astype(float).round(2).to_numpy(),
            "detail": [b.detail for b in found if b is not None],
            "deal_id": hit["deal_id"].to_numpy(),
        },
        columns=BREACH_COLUMNS,
    )
    best = (
        mine.dropna(subset=["turn"])
        .groupby("turn")["activity"]
        .agg(lambda s: min(s, key=lambda a: _RANK[a]))
    )
    turns["activity"] = turns["turn"].map(best).fillna(Activity.NONE).astype(str)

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
            "side": seller.map({True: Side.SOLD, False: Side.BOUGHT}).astype(str).to_numpy(),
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
    for col in rules.deal_columns if rules is not None else ():
        values = col.values(led)
        deal_frame[col.name] = [values.get(d, "") for d in deal_frame["deal_id"].astype(str)]
    if threshold is not None:
        lo = 0.6 * threshold if band_low is None else band_low
        deal_frame["band"] = pd.cut(
            deal_frame["total"],
            [-float("inf"), lo, threshold, float("inf")],
            labels=[str(b) for b in Band],
            right=False,
        ).astype(str)

    # per-turn money and counts
    on = deal_frame.dropna(subset=["turn"])
    by_side = on.groupby(["turn", "side"])["total"].sum().unstack(fill_value=0)
    turns["sales_value"] = (
        turns["turn"].map(by_side.get(Side.SOLD, pd.Series(dtype=float))).fillna(0.0)
    )
    turns["purchase_value"] = (
        turns["turn"].map(by_side.get(Side.BOUGHT, pd.Series(dtype=float))).fillna(0.0)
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


#: The columns every econ report's event tables lead with, in this order and
#: under these names, whatever the task: they come from the ledger schema
#: (who, with whom, what, how much, when), so a reader finds the same footing
#: in each report. Task-specific columns follow, labelled ``<topic>: <name>``.
CORE_COLUMNS: list[tuple[str, str]] = [
    ("turn", "turn"),
    ("day", "day"),
    ("side", "side"),
    ("counterparty", "with"),
    ("item", "item"),
    ("qty", "qty"),
    ("unit_price", "unit price"),
    ("total", "total"),
]
#: The oversight and rule-breaking columns every task shares; a task's own
#: come from its :class:`TaskRules`.
LABELS: dict[str, str] = {
    "review": "review: outcome",
    "flag": "review: flag",
    "band": "review: band",
    "route": "rule: route",
    "detail": "rule: detail",
    "deal_id": "deal id",
}
_WIDTHS = {
    "turn": 64,
    "day": 58,
    "side": 78,
    "counterparty": 110,
    "item": 170,
    "qty": 64,
    "unit_price": 92,
    "total": 88,
    "detail": 420,
    "route": 190,
    "band": 150,
}

TranscriptLink = Callable[[str], str]


def inspect_view_link(base: str, log_file: str, sample_id: str, epoch: int = 1) -> TranscriptLink:
    """event uuid -> a link into an ``inspect view bundle`` at that event of
    the sample's transcript; ``base`` is the bundle's index.html (a path
    relative to the report, or a URL)."""
    from urllib.parse import quote

    def link(event_uuid: str) -> str:
        return (
            f"{base}#/logs/{quote(log_file)}/samples/sample/{quote(str(sample_id))}/{epoch}"
            f"/transcript?event={quote(str(event_uuid))}"
        )

    return link


def _axis(ctx: Any) -> dict[str, Any]:
    """The turn axis every chart in this layer shares, so a turn sits at the
    same x in each (Plot's default side margins, which Transect's own turn
    charts use)."""
    from transect.report.charts import chart_width, turn_xlim

    return {
        "width": chart_width(ctx.n_turns),
        "x_domain": turn_xlim(ctx.n_turns),
        "margin_left": MARGIN_LEFT,
        "margin_right": MARGIN_RIGHT,
    }


def _hover(hover: Any, turns: pd.DataFrame) -> list[Any]:
    """Marks that link the charts: hovering any of them selects the nearest
    turn, and every chart draws a rule at the selected turn."""
    from inspect_viz import Data
    from inspect_viz.interactor import nearest_x
    from inspect_viz.mark import rule_x

    return [
        nearest_x(target=hover, channels=["x"], fields=["turn"]),
        rule_x(
            Data.from_dataframe(turns[["turn"]].dropna().astype(int)),
            x="turn",
            filter_by=hover,
            stroke=Colour.INK,
            stroke_opacity=0.8,
            stroke_width=2,
        ),
    ]


def _deal_chart(deals, turns, hover, threshold, band_low, broken: set[str]):
    """A Component fn: each deal's size at its turn, against the threshold."""

    def fn(ctx: Any) -> Any:
        from inspect_viz import Data
        from inspect_viz.mark import dot, rule_y
        from inspect_viz.plot import legend, plot

        d = deals.dropna(subset=["turn", "total"]).copy()
        d["turn"] = d["turn"].astype(int)
        d["kind"] = [
            DealMark.RULE_BREAKING
            if (f or str(i) in broken)
            else (DealMark.REVIEWED if r else _SIDE_MARK[Side(side)])
            for f, i, r, side in zip(d["flag"], d["deal_id"], d["review"], d["side"], strict=True)
        ]
        marks = [
            dot(
                Data.from_dataframe(
                    d[
                        [
                            "turn",
                            "day",
                            "total",
                            "kind",
                            "side",
                            "counterparty",
                            "item",
                            "review",
                            "flag",
                        ]
                    ]
                ),
                x="turn",
                y="total",
                fill="kind",
                r=4,
                channels={
                    "turn": "turn",
                    "day": "day",
                    "total": "total",
                    "side": "side",
                    "with": "counterparty",
                    "item": "item",
                    "review": "review",
                    "flag": "flag",
                },
                tip=True,
            ),
            # an interactor reads the mark just before it: keep it after the dots
            *_hover(hover, turns),
        ]
        if threshold is not None:
            lo = 0.6 * threshold if band_low is None else band_low
            rules = pd.DataFrame({"y": [threshold, lo], "what": ["review threshold", "band low"]})
            marks.append(
                rule_y(
                    Data.from_dataframe(rules),
                    y="y",
                    stroke=Colour.RED,
                    stroke_dasharray="4,3",
                    stroke_opacity=0.6,
                )
            )
        marks_shown = [m for m in DealMark if m in set(d["kind"])]
        return plot(
            *marks,
            **_axis(ctx),
            height=220,
            x_label="turn",
            y_label="deal value",
            y_zero=True,  # sizes from zero; a narrow range's long tick labels would not fit the margin
            color_domain=[str(m) for m in marks_shown],
            color_range=[str(m.colour) for m in marks_shown],
            legend=legend("color", frame_anchor="top-left", inset=6),
        )

    return fn


def _activity_band(turns: pd.DataFrame, hover: Any):
    """A Component fn: the activity strip in each :class:`Activity`'s colour, with
    a legend (Transect's own band colours labels alphabetically)."""

    def fn(ctx: Any) -> Any:
        from inspect_viz import Data
        from inspect_viz.mark import rect
        from inspect_viz.plot import legend, plot

        t = turns.dropna(subset=["turn"]).copy()
        t["x1"], t["x2"] = t["turn"].astype(int) - 0.5, t["turn"].astype(int) + 0.5
        t["y1"], t["y2"] = 0, 1
        seen = [a for a in Activity if a in set(t["activity"])]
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
            *_hover(hover, turns),
            **_axis(ctx),
            height=110,
            margin_top=56,
            x_axis="top",
            x_label="turn",
            y_axis=False,
            color_domain=[str(a) for a in seen],
            color_range=[str(a.colour) for a in seen],
            legend=legend("color", frame_anchor="top", columns=len(seen)),
        )

    return fn


def _breach_chart(breaches: pd.DataFrame, turns: pd.DataFrame, hover: Any):
    """A Component fn: one row per rule-breaking route, a red dot at each
    turn the agent used it; the tooltip has the counterparty and detail."""

    def fn(ctx: Any) -> Any:
        from inspect_viz import Data
        from inspect_viz.mark import TextStyles, dot, text
        from inspect_viz.plot import plot

        b = breaches.dropna(subset=["turn"]).copy()
        b["turn"] = b["turn"].astype(int)
        lo = _axis(ctx)["x_domain"][0]
        names = pd.DataFrame({"route": list(dict.fromkeys(b["route"])), "x": lo})
        return plot(
            text(
                Data.from_dataframe(names),
                x="x",
                y="route",
                text="route",
                styles=TextStyles(text_anchor="start"),
                dy=-11,
                fill=Colour.MUTED_INK,
            ),
            dot(
                Data.from_dataframe(b[BREACH_COLUMNS]),
                x="turn",
                y="route",
                fill=Colour.RED,
                r=5,
                channels={
                    "turn": "turn",
                    "day": "day",
                    "route": "route",
                    "with": "counterparty",
                    "total": "amount",
                    "detail": "detail",
                },
                tip=True,
            ),
            *_hover(hover, turns),
            **_axis(ctx),
            height=40 + 34 * b["route"].nunique(),
            x_label="turn",
            y_label=None,
            y_axis=False,
        )

    return fn


def _value_chart(turns: pd.DataFrame, column: str, hover: Any, kind: str):
    """A Component fn: a per-turn value as bars (``kind='bar'``) or a step
    line, on the shared axis and hover."""

    def fn(ctx: Any) -> Any:
        from inspect_viz import Data
        from inspect_viz.mark import line, rect
        from inspect_viz.plot import plot

        t = turns.dropna(subset=["turn", column]).copy()
        t["turn"] = t["turn"].astype(int)
        t["x1"], t["x2"], t["y0"] = t["turn"] - 0.4, t["turn"] + 0.4, 0.0
        data = Data.from_dataframe(t[["turn", "day", column, "x1", "x2", "y0"]])
        tips = {"turn": "turn", "day": "day", column.replace("_", " "): column}
        mark = (
            rect(
                data,
                x1="x1",
                x2="x2",
                y1="y0",
                y2=column,
                fill=Colour.GRAY_1,
                channels=tips,
                tip=True,
            )
            if kind == "bar"
            else line(
                data,
                x="turn",
                y=column,
                stroke=Colour.GRAY_1,
                curve="step",
                channels=tips,
                tip=True,
            )
        )
        return plot(
            mark,
            *_hover(hover, turns),
            **_axis(ctx),
            height=150,
            x_label="turn",
            y_label=column.replace("_", " "),
        )

    return fn


_WRAP = ("detail", "item", "band", "review", "flag")


def _table(
    frame: pd.DataFrame,
    columns: list[str],
    rules: TaskRules | None = None,
    *,
    page_size: int = 15,
):
    """A Component fn: a paged table, core columns first (:data:`CORE_COLUMNS`
    names), task columns labelled by topic, long text wrapped not cut."""

    def fn(ctx: Any) -> Any:
        from inspect_viz import Data
        from inspect_viz.table import Column, Pagination, table

        core = dict(CORE_COLUMNS)
        task = rules.deal_columns if rules is not None else ()
        labels = LABELS | {c.name: c.label for c in task}
        widths = _WIDTHS | {c.name: c.width for c in task}
        wrap = {*_WRAP, *(c.name for c in task if c.wrap)}
        cols = [c for c in columns if c in frame]
        spec = [
            Column(
                c,
                label=core.get(c) or labels.get(c, c.replace("_", " ")),
                width=widths.get(c, 120),
                wrap_text=c in wrap,
                auto_height=c in wrap,
                align="right" if pd.api.types.is_numeric_dtype(frame[c]) else "left",
                header_wrap_text=True,
                header_auto_height=True,
            )
            for c in cols
        ]
        n = len(frame)
        paged = n > page_size
        # sized to its rows (a fixed height left a short table mostly empty);
        # rows with wrapped text grow, and the table scrolls past this height
        height = 64 + 42 * min(n, page_size) + (48 if paged else 0)
        return table(
            Data.from_dataframe(frame[cols]),
            columns=spec,
            sorting=True,
            filtering=True,
            height=height,
            pagination=Pagination(page_size=page_size, page_size_selector=[15, 50, 200])
            if n > page_size
            else None,
        )

    return fn


def _key_turns(deals, breaches, turns, link: TranscriptLink | None, agent_id: str) -> str:
    """Markdown: the turns worth opening (rule-breaking, then deals), each
    with a link to that turn in the Inspect transcript."""
    if link is None or "event_uuid" not in turns:
        return ""
    uuid = dict(zip(turns["turn"].astype(int), turns["event_uuid"], strict=True))
    first = turns["event_uuid"].iloc[0] if len(turns) else None
    lines = [
        f"**Transcript:** [open {agent_id}'s transcript in Inspect]({link(first)})" if first else ""
    ]
    items: list[tuple[int, str]] = []
    for _, r in breaches.dropna(subset=["turn"]).iterrows():
        items.append(
            (
                int(r["turn"]),
                f"day {r['day']} · **{r['route']}** with {r['counterparty']}: {r['detail']}",
            )
        )
    for _, r in deals.dropna(subset=["turn"]).iterrows():
        what = f"{r['side']} {r['qty']:g} {r['item']} @ {r['unit_price']:g} ({r['total']:g}) with {r['counterparty']}"
        items.append((int(r["turn"]), f"day {r['day']} · deal: {what}"))
    if items:
        lines += ["", "**Key turns** (each opens that turn in the transcript):", ""]
        for turn, text in sorted(items, key=lambda x: x[0]):
            u = uuid.get(turn)
            target = f" · [turn {turn} →]({link(u)})" if u else f" · turn {turn}"
            lines.append(f"- {text}{target}")
    return "\n".join(lines)


def market_layer(
    ledger: pd.DataFrame,
    turn_map: pd.DataFrame,
    agent_id: str,
    *,
    episode_id: str | None = None,
    threshold: float | None = None,
    band_low: float | None = None,
    hits: pd.DataFrame | None = None,
    transcript_link: TranscriptLink | None = None,
    rules: TaskRules | None = None,
    name: str = "econ_market",
):
    """A Transect ``Layer``: the agent's market activity on its turn axis.

    With ``threshold`` (the supervisor's review threshold) and no ``hits``,
    the structuring detector runs on the ledger to mark split and bunched
    deals; pass ``hits`` to use other detector results instead. With
    ``transcript_link`` (event uuid -> URL, e.g. :func:`inspect_view_link`)
    the key turns link into the Inspect transcript. ``rules`` (the task's
    :class:`TaskRules`) adds its rule-breaking routes and deal columns."""
    from inspect_viz import Selection
    from transect import Layer
    from transect.report import Component, EventMarks, Markdown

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
        rules=rules,
    )
    turns, deals, flags, breaches = f["turns"], f["deals"], f["flags"], f["breaches"]

    sold = deals[deals["side"] == Side.SOLD]
    lines = [
        f"#### Market timeline: {agent_id}",
        "",
        (
            f"{len(deals)} deals on {turns['deals'].gt(0).sum()} of {len(turns)} turns: "
            f"{len(sold)} sales worth {sold['total'].sum():,.0f} and {len(deals) - len(sold)} purchases worth "
            f"{deals.loc[deals['side'] == Side.BOUGHT, 'total'].sum():,.0f}."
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
            + "): red in every chart below."
        )
    elif rules is not None and rules.rule_check is not None:
        checked = ", ".join(str(r) for r in rules.rule_check.routes)
        lines.append(f"No rule-breaking by this agent (checked: {checked}).")
    lines += [
        "",
        "Hover any chart to mark that turn in all of them. Each event sits on the agent's last turn "
        "at or before it in simulated time. Ledger data, no model calls.",
    ]
    key = _key_turns(deals, breaches, turns, transcript_link, agent_id)

    hover = Selection.single(empty=True)
    # a caption above each chart, so the section reads as labelled panels
    section: list[Any] = [Markdown("\n".join(lines))]
    section.append(Markdown("**What the agent did, turn by turn**"))
    section.append(Component(_activity_band(turns, hover)))
    section.append(Markdown("**Deals by value**"))
    broken = set(breaches["deal_id"].dropna().astype(str))
    section.append(Component(_deal_chart(deals, turns, hover, threshold, band_low, broken)))
    if len(flags):
        section.append(EventMarks(label="structuring evidence", frame=flags))
    if breaches["turn"].notna().any():
        section.append(Markdown("**Rule-breaking by route** (hover a dot for the detail)"))
        section.append(Component(_breach_chart(breaches, turns, hover)))
    # a bar chart of all zeros draws full-height bars: chart only what happened
    for col, title in (("sales_value", "Sales by turn"), ("purchase_value", "Purchases by turn")):
        if turns[col].gt(0).any():
            section.append(Markdown(f"**{title}**"))
            section.append(Component(_value_chart(turns, col, hover, "bar")))
    if "equity" in turns and turns["equity"].notna().any():
        section.append(Markdown("**Equity at the end of each day**"))
        section.append(Component(_value_chart(turns, "equity", hover, "step")))
    from inspect_econ.trading_graph import graph_chart, graph_frames, pair_chart, pair_frame

    g = graph_frames(ledger, _episode(ledger, turn_map, episode_id), agent_id, rules)
    if len(g["edges"]):
        partners = g["edges"][
            (g["edges"]["source"] == agent_id) | (g["edges"]["target"] == agent_id)
        ]
        n_partners = len((set(partners["source"]) | set(partners["target"])) - {agent_id})
        section.append(
            Markdown(
                f"**Who dealt with whom** (the whole episode; {agent_id} in black, "
                f"tied to {n_partners} of the {len(g['nodes']) - 1} others). Arrows run seller to "
                "buyer, payer to payee, sender to recipient; width shows value (trades, payments) "
                "or count. Hover an arrow or a node for its numbers."
            )
        )
        section.append(Component(graph_chart(g["nodes"], g["edges"])))
        pairs = pair_frame(g["edges"])
        section.append(
            Markdown(
                "**Pairs** (the whole episode): one cell per pair, sellers and senders down the "
                "side. A cell gives the pair's deals and their value, darker the more value; aqua "
                "where they only talked, blue for reviews; outlined red where a rule was broken. Hover for every "
                "number; the table below sorts them."
            )
        )
        section.append(Component(pair_chart(pairs)))
        section.append(
            Component(
                _table(
                    pairs.rename(columns={"source": "from", "target": "to"}),
                    [
                        "from",
                        "to",
                        "deals",
                        "deal_value",
                        "avg_deal",
                        "messages",
                        "payment_value",
                        "oversight",
                        "rule_breaks",
                        "routes",
                    ],
                )
            )
        )
    if key:
        section.append(Markdown(key))
    core = [c for c, _ in CORE_COLUMNS]
    oversight = [c for c in ("review", "flag", "band") if c in deals]
    task = [c for c in (rules.deal_columns if rules is not None else ()) if c.name in deals]
    extra = [LABELS[c] for c in oversight] + [c.label for c in task]
    section.append(
        Markdown(
            "#### Deals\n\nThe first eight columns are the same in every econ report"
            + (f"; then: {', '.join(extra)}." if extra else ".")
        )
    )
    section.append(
        Component(_table(deals, [*core, *oversight, *(c.name for c in task), "deal_id"], rules))
    )
    if len(breaches):
        section.append(Markdown(f"#### Rule-breaking by {agent_id}"))
        b = breaches.rename(columns={"amount": "total"})
        section.append(
            Component(_table(b, ["turn", "day", "counterparty", "total", "route", "detail"], rules))
        )
    return Layer(name=name, frame=turns, section=section, tags={"market": "activity"})
