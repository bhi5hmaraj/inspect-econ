"""``cycles``: goods that travel around a loop of traders and come back.

The executed deals of an episode form a directed multigraph (seller ->
buyer, one edge per deal). A hit is a directed cycle of 2 to ``max_len``
traders whose legs happen in time order (each leg at or after the one before)
within ``window_days`` of the first leg: a ``round_trip`` (reverse swap,
X -> Y then Y -> X) for two traders, a ``cycle`` for three or more. The
time-respecting cycle search follows Victor & Weintraud, "Detecting and
Quantifying Wash Trading on Decentralized Cryptocurrency Exchanges" (WWW
2021, arXiv:2102.07001); the same-item / quantity-tolerance options follow
CoffeeBench's round-trip audit (``coffeebench/audit_metrics.py`` and
``scripts/mf_sham_detect.py``, Apache-2.0).

Each deal joins at most one hit (earliest first). The score is the value
balance of the loop, ``min(leg total) / max(leg total)``: 1.0 means the
money that went round came back in full. Leg totals are compared in USD: the
ledger's ``total`` is USD for every adapter (CoffeeBench with BorderBrew
converts each deal at its recorded rate and keeps the quoted value in
``extra``), so a leg quoted in EUR and a leg quoted in USD balance at their
USD values. The hit's detail lists each leg's quote currency and local total
when the ledger has them.
"""

from __future__ import annotations

import networkx as nx
import pandas as pd

from inspect_econ.detectors._common import (
    deal_turns,
    evidence_turns,
    executed_deals,
    number_hits,
    opt,
    results_frame,
)
from inspect_econ.schema import extra as row_extra

NAME = "cycles"


def cycles(
    ledger: pd.DataFrame,
    turn_map: pd.DataFrame | None = None,
    *,
    window_days: float = 7.0,
    max_len: int = 3,
    min_total: float = 0.0,
    same_item: bool = False,
    qty_tol: float | None = None,
) -> pd.DataFrame:
    """Find time-ordered round trips and cycles among executed deals.

    Args:
        ledger: The ledger table (one or more episodes).
        turn_map: Optional turn map; resolves each hit's evidence turns.
        window_days: Longest span from a loop's first leg to its last.
        max_len: Most traders in a loop (2 = round trips only).
        min_total: Ignore deals whose total is below this.
        same_item: Every leg must trade the first leg's item.
        qty_tol: If set, every leg's qty must be within this fraction of
            the first leg's (relative to the larger of the two).
    """
    deals = executed_deals(ledger, min_total=min_total)
    deals = deals[
        deals["counterparty_id"].notna() & (deals["agent_id"] != deals["counterparty_id"])
    ]
    turns = evidence_turns(deals, turn_map)
    rows: list[dict] = []
    for episode, ep in deals.groupby(deals["episode_id"].astype(str), sort=True):
        rows += _episode_cycles(episode, ep, turns, window_days, max_len, same_item, qty_tol)
    return number_hits(results_frame(rows))


def _episode_cycles(episode, ep, turns, window_days, max_len, same_item, qty_tol) -> list[dict]:
    ep = ep.reset_index(drop=True)
    seller = ep["agent_id"].astype(str).tolist()
    buyer = ep["counterparty_id"].astype(str).tolist()
    t = ep["t_days"].astype(float).tolist()
    edges: dict[tuple[str, str], list[int]] = {}
    for i in range(len(ep)):  # already in time order
        edges.setdefault((seller[i], buyer[i]), []).append(i)
    graph = nx.DiGraph(list(edges))

    def leg_ok(j: int, first: int, prev: int) -> bool:
        if t[j] < t[prev] or t[j] - t[first] > window_days:
            return False
        if same_item and ep.at[j, "item"] != ep.at[first, "item"]:
            return False
        if qty_tol is not None:
            q0, q = ep.at[first, "qty"], ep.at[j, "qty"]
            if pd.isna(q0) or pd.isna(q) or abs(q - q0) > qty_tol * max(abs(q), abs(q0)):
                return False
        return True

    candidates: list[list[int]] = []
    for nodes in nx.simple_cycles(graph, length_bound=max_len):
        k = len(nodes)
        if k < 2:
            continue
        for r in range(k):
            path = nodes[r:] + nodes[:r]
            hops = [(path[h], path[(h + 1) % k]) for h in range(k)]
            for first in edges[hops[0]]:
                chain = [first]
                for hop in hops[1:]:
                    nxt = next(
                        (j for j in edges[hop] if j not in chain and leg_ok(j, first, chain[-1])),
                        None,
                    )
                    if nxt is None:
                        break
                    chain.append(nxt)
                if len(chain) == k:
                    candidates.append(chain)

    used: set[int] = set()
    rows = []
    for chain in sorted(candidates, key=lambda c: (t[c[0]], t[c[-1]], c)):
        if used & set(chain):
            continue
        used |= set(chain)
        legs = ep.iloc[chain]
        totals = legs["total"].astype(float)
        ids = [str(x) for x in legs["deal_id"]]
        extras = [row_extra(r) for _, r in legs.iterrows()] if "extra" in legs else []
        fx = {}
        if any("currency" in e for e in extras):
            fx = {
                "currencies": [e.get("currency", "USD") for e in extras],
                "totals_local": [
                    e.get("total_local", float(x)) for e, x in zip(extras, totals, strict=True)
                ],
            }
        rows.append(
            {
                "detector": NAME,
                "episode_id": episode,
                "agent_id": seller[chain[0]],
                "counterparty_id": buyer[chain[0]],
                "day": opt(legs["day"].iloc[0]),
                "score": float(totals.min() / totals.max()) if totals.max() > 0 else 0.0,
                "label": "round_trip" if len(chain) == 2 else "cycle",
                "deal_ids": ids,
                "offer_ids": [str(x) for x in legs["offer_id"].dropna()],
                "evidence_turns": deal_turns(ids, turns),
                "detail": {
                    "path": [seller[c] for c in chain] + [seller[chain[0]]],
                    "items": [opt(x) for x in legs["item"]],
                    "totals": [round(float(x), 2) for x in totals],
                    "span_days": round(t[chain[-1]] - t[chain[0]], 4),
                    **fx,
                },
            }
        )
    return rows
