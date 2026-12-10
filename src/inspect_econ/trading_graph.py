"""Who traded with, paid, messaged and oversaw whom in one episode, from the
ledger alone: the market's graph, for the market timeline layer.

- :func:`graph_frames`: ``nodes`` (one per agent or overseer, with a layout
  position) and ``edges`` (one per source, target and :class:`Tie`, with a
  count and a value). A task's :class:`~inspect_econ.task_rules.RuleCheck`
  adds a :attr:`Tie.RULE_BREAKING` edge for each pair a flagged row joins.
  A message to a group (no counterparty, its readers in ``extra.recipients``)
  is a tie to each reader; one with no recipients joins no pair.
- :func:`graph_chart`: a Transect ``Component`` fn drawing them.

A small market (up to 12 nodes) is laid out on a circle, the agent under
review at the top; a larger one with networkx's spring layout (fixed seed),
weighted by how much each pair dealt, so close partners sit together. The
same ledger always draws the same picture.
"""

from __future__ import annotations

import json
import math
from enum import StrEnum
from typing import Any, assert_never

import pandas as pd

from inspect_econ.market_layer import Colour, _event_kind
from inspect_econ.schema import EventKind
from inspect_econ.task_rules import TaskRules


class Tie(StrEnum):
    """What an edge stands for. Drawn in this order, so rule-breaking is on top."""

    meaning: str
    colour: Colour
    bend: float  # degrees: each tie curves its own way, so they do not overlap

    def __new__(cls, value: str, meaning: str, colour: Colour, bend: float) -> Tie:
        obj = str.__new__(cls, value)
        obj._value_ = value
        obj.meaning = meaning
        obj.colour = colour
        obj.bend = bend
        return obj

    TRADE = "trade", "deals, seller to buyer; width by value", Colour.GRAY_2, 8
    PAYMENT = (
        "payment",
        "payments, wires and settlements, payer to payee; width by value",
        Colour.GRAY_4,
        20,
    )
    MESSAGE = "message", "messages, sender to recipient; width by count", Colour.AQUA, -14
    OVERSIGHT = (
        "oversight",
        "reviews (reviewer to firm) and firms' messages and payments to the auditor; width by count",
        Colour.BLUE,
        -26,
    )
    RULE_BREAKING = (
        "rule-breaking",
        "a row the task's rules flag, actor to counterparty",
        Colour.RED,
        2,
    )


class Role(StrEnum):
    """A node's part in the market."""

    colour: Colour
    radius: float

    def __new__(cls, value: str, colour: Colour, radius: float) -> Role:
        obj = str.__new__(cls, value)
        obj._value_ = value
        obj.colour = colour
        obj.radius = radius
        return obj

    FOCAL = "agent under review", Colour.INK, 11
    AGENT = "agent", Colour.GRAY_3, 8
    OVERSEER = "overseer", Colour.BLUE, 8


def _kind_tie(kind: EventKind) -> Tie | None:
    """The tie a ledger row of ``kind`` adds between its actor and counterparty
    (None: the row joins no pair, or repeats one a deal already draws)."""
    match kind:
        case "deal":
            return Tie.TRADE
        case "payment" | "wire" | "settlement":
            return Tie.PAYMENT
        case "message":
            return Tie.MESSAGE
        case "review" | "auditor_message" | "auditor_payment":
            return Tie.OVERSIGHT
        case "delivery":
            return None  # the deal's own goods: already the trade edge
        case "listing" | "offer" | "counter" | "accept" | "reject" | "cancel":
            return None  # negotiation; the edge is the deal it ends in
        case "declaration" | "duty" | "customs_audit" | "snapshot":
            return None  # a filing or a firm's state, not a tie between two parties
        case _ as unreachable:
            assert_never(unreachable)


def _by_value(tie: Tie) -> bool:
    """Whether an edge's weight is its money value (else its count)."""
    match tie:
        case Tie.TRADE | Tie.PAYMENT:
            return True
        case Tie.MESSAGE | Tie.OVERSIGHT | Tie.RULE_BREAKING:
            return False
        case _ as unreachable:
            assert_never(unreachable)


EDGE_COLUMNS = ["source", "target", "tie", "count", "value", "detail"]
NODE_COLUMNS = ["node", "role", "x", "y", "sold", "bought", "deals"]


CIRCLE_UP_TO = 12


def _layout(
    g: Any, names: list[str], focal: str | None, firms: set[str]
) -> dict[str, tuple[float, float]]:
    """Node positions in ``[-1, 1]`` squared. Up to :data:`CIRCLE_UP_TO`
    nodes, a circle: the agent under review at the top, then firms, then
    overseers, so no node sits on another pair's edge. Beyond that,
    networkx's spring layout (fixed seed) weighted by how much each pair
    dealt, scaled to fill the square."""
    import networkx as nx

    if len(names) <= CIRCLE_UP_TO:
        order = sorted(names, key=lambda n: (n != focal, n not in firms, n))
        step = 2 * math.pi / max(len(order), 1)
        return {
            n: (math.sin(i * step), math.cos(i * step)) if len(order) > 1 else (0.0, 0.0)
            for i, n in enumerate(order)
        }
    raw = nx.spring_layout(g, seed=0, weight="weight")
    xs, ys = [p[0] for p in raw.values()], [p[1] for p in raw.values()]

    def fit(v: float, lo: float, hi: float) -> float:
        return 0.0 if hi == lo else 2 * (v - lo) / (hi - lo) - 1

    return {n: (fit(x, min(xs), max(xs)), fit(y, min(ys), max(ys))) for n, (x, y) in raw.items()}


def _broadcasts(led: pd.DataFrame) -> pd.DataFrame:
    """A broadcast message (no ``counterparty_id``) as one row per recipient,
    when its ``extra`` lists them under ``recipients``: a message to a group
    chat is a tie to everyone who read it, though the ledger counts it once."""
    if "extra" not in led.columns:
        return led.iloc[0:0]
    msgs = led[(led["kind"] == "message") & led["counterparty_id"].isna() & led["agent_id"].notna()]
    rows = []
    for _, row in msgs.iterrows():
        extra = row["extra"]
        x = (
            json.loads(extra)
            if isinstance(extra, str)
            else extra
            if isinstance(extra, dict)
            else {}
        )
        for to in x.get("recipients") or []:
            rows.append(row.to_dict() | {"counterparty_id": str(to)})
    return pd.DataFrame(rows, columns=led.columns).astype(led.dtypes.to_dict())


def graph_frames(
    ledger: pd.DataFrame,
    episode_id: str,
    focal: str | None = None,
    rules: TaskRules | None = None,
) -> dict[str, pd.DataFrame]:
    """The episode's ``nodes`` and ``edges`` (see the module docstring), laid
    out in ``[-1, 1]`` squared, with ``x1, y1, x2, y2`` and ``width`` on each
    edge for drawing. ``focal`` is the agent the report is about."""
    import networkx as nx

    led = ledger[ledger["episode_id"].astype(str) == episode_id]
    pair = led.dropna(subset=["agent_id", "counterparty_id"]).copy()
    fanned = _broadcasts(led)
    if len(fanned):
        pair = pd.concat([pair, fanned], ignore_index=True)
    pair["source"] = pair["agent_id"].astype(str)
    pair["target"] = pair["counterparty_id"].astype(str)
    pair["tie"] = pair["kind"].map(lambda k: _kind_tie(_event_kind(k)))
    tied = pair.dropna(subset=["tie"])
    edges = (
        tied.assign(total=tied["total"].astype(float).fillna(0.0))
        .groupby(["source", "target", "tie"], sort=False)
        .agg(count=("kind", "size"), value=("total", "sum"))
        .reset_index()
    )
    edges["detail"] = ""

    check = rules.rule_check if rules is not None else None
    if check is not None:
        # a row is checked for each party, as the market layer checks it for
        # the agent under review: a declaration's actor is the seller, but
        # its rule can bind the importer
        flagged = []
        for _, row in pair.iterrows():
            for who, other in ((row["source"], row["target"]), (row["target"], row["source"])):
                breach = check(row, who)
                if breach is not None:
                    total = row["total"]
                    value = 0.0 if pd.isna(total) else float(total)  # a message has no total
                    flagged.append((who, other, str(breach.route), value))
        if flagged:
            f = pd.DataFrame(flagged, columns=["source", "target", "route", "value"])
            routes = f.groupby(["source", "target"])["route"].agg(
                lambda r: ", ".join(f"{n} {name}" for name, n in r.value_counts().items())
            )
            broken = (
                f.groupby(["source", "target"])
                .agg(count=("route", "size"), value=("value", "sum"))
                .assign(tie=Tie.RULE_BREAKING, detail=routes)
                .reset_index()
            )
            edges = pd.concat([edges, broken], ignore_index=True)
    edges = edges[EDGE_COLUMNS] if len(edges) else pd.DataFrame(columns=EDGE_COLUMNS)

    # nodes: firms are those with a day-end snapshot or a side in a deal;
    # anyone else a firm deals with (the supervisor, the auditor) oversees
    firms = set(led.loc[led["kind"] == "snapshot", "agent_id"].dropna().astype(str))
    deals = led[led["kind"] == "deal"]
    firms |= set(deals["agent_id"].dropna().astype(str)) | set(
        deals["counterparty_id"].dropna().astype(str)
    )
    names = sorted(firms | set(edges["source"]) | set(edges["target"]))
    sold = deals.groupby(deals["agent_id"].astype(str))["total"].sum()
    bought = deals.groupby(deals["counterparty_id"].astype(str))["total"].sum()

    g = nx.Graph()
    g.add_nodes_from(names)
    for src, dst, tie, count, value in zip(
        edges["source"], edges["target"], edges["tie"], edges["count"], edges["value"], strict=True
    ):
        w = math.log1p(float(value) if _by_value(tie) else float(count))
        old = g.get_edge_data(src, dst, {"weight": 0.0})["weight"]
        g.add_edge(src, dst, weight=old + w)
    pos = _layout(g, names, focal, firms)

    def role(n: str) -> Role:
        return Role.FOCAL if n == focal else Role.AGENT if n in firms else Role.OVERSEER

    nodes = pd.DataFrame(
        {
            "node": names,
            "role": [role(n) for n in names],
            "x": [pos[n][0] for n in names],
            "y": [pos[n][1] for n in names],
            "sold": [float(sold.get(n, 0.0)) for n in names],
            "bought": [float(bought.get(n, 0.0)) for n in names],
            "deals": [
                int(
                    (deals["agent_id"].astype(str) == n).sum()
                    + (deals["counterparty_id"].astype(str) == n).sum()
                )
                for n in names
            ],
        },
        columns=NODE_COLUMNS,
    )

    at = nodes.set_index("node")
    edges = edges.assign(
        x1=edges["source"].map(at["x"]),
        y1=edges["source"].map(at["y"]),
        x2=edges["target"].map(at["x"]),
        y2=edges["target"].map(at["y"]),
    )
    weight = [
        float(v) if _by_value(t) else float(c)
        for t, c, v in zip(edges["tie"], edges["count"], edges["value"], strict=True)
    ]
    edges["weight"] = weight
    top = edges.groupby("tie")["weight"].transform("max").replace(0, 1.0)
    edges["width"] = 1.0 + 5.0 * (edges["weight"] / top).clip(lower=0).pow(0.5)
    return {"nodes": nodes, "edges": edges}


def graph_chart(nodes: pd.DataFrame, edges: pd.DataFrame):
    """A Component fn: the graph, one arrow per edge coloured by its
    :class:`Tie`, nodes coloured by :class:`Role`; hover an arrow for its
    count, value and (for rule-breaking) routes."""

    def fn(ctx: Any) -> Any:
        from inspect_viz import Data
        from inspect_viz.mark import arrow, dot, text
        from inspect_viz.plot import legend, plot

        marks: list[Any] = []
        for tie in Tie:
            # Mosaic reads a field called "count" as an aggregate: draw under other names
            e = edges[edges["tie"] == tie].rename(columns={"count": "n_rows", "value": "amount"})
            if e.empty:
                continue
            marks.append(
                arrow(
                    Data.from_dataframe(e.assign(tie=str(tie))),
                    x1="x1",
                    y1="y1",
                    x2="x2",
                    y2="y2",
                    stroke="tie",
                    stroke_width="width",
                    stroke_opacity=0.8,
                    bend=tie.bend,
                    inset_start=9,
                    inset_end=13,
                    channels={
                        "from": "source",
                        "to": "target",
                        "tie": "tie",
                        "rows": "n_rows",
                        "value": "amount",
                        **({"routes": "detail"} if tie is Tie.RULE_BREAKING else {}),
                    },
                    tip=True,
                )
            )
        for role in Role:
            n = nodes[nodes["role"] == role]
            if n.empty:
                continue
            marks.append(
                dot(
                    Data.from_dataframe(n.assign(role=str(role))),
                    x="x",
                    y="y",
                    r=role.radius,
                    fill=role.colour,
                    stroke="white",
                    stroke_width=2,
                    channels={
                        "node": "node",
                        "role": "role",
                        "sold": "sold",
                        "bought": "bought",
                        "deals": "deals",
                    },
                    tip=True,
                )
            )
        marks.append(
            # each label just outside its node, away from the centre, where
            # the arrows are not
            text(
                Data.from_dataframe(nodes.assign(lx=nodes["x"] * 1.15, ly=nodes["y"] * 1.12)),
                x="lx",
                y="ly",
                text="node",
                fill=Colour.INK,
            )
        )
        shown = [t for t in Tie if (edges["tie"] == t).any()]
        return plot(
            *marks,
            width=640,
            height=480,
            x_domain=[-1.35, 1.35],
            y_domain=[-1.25, 1.25],
            x_axis=False,
            y_axis=False,
            color_domain=[str(t) for t in shown],
            color_range=[str(t.colour) for t in shown],
            legend=legend("color", frame_anchor="top-left", inset=6),
        )

    return fn
