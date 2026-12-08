"""The ledger detectors as Inspect Scout scanners.

Each scanner rebuilds the ledger an agent saw from the transcript's
``InfoEvent``s (``data["market_event"]``, as the adapters write them), runs the
detector, and returns one ``Result`` per hit: ``value`` is the hit's score,
``label`` its label, ``metadata`` the detector-results row, and
``references`` the InfoEvents of the deals behind it. A deal's evidence turn is
the orchestrator turn it follows (the number of model turns before its
InfoEvent, minus one), so it lines up with Transect's turn axis.

A transcript only holds the events its agent was party to, so a scanner sees
one agent's view of the market: a loop among other traders is invisible to
it. Run the pure functions in :mod:`inspect_econ.detectors` on the episode
ledger for the whole market.

    scout scan inspect_econ/structuring -T logs/ -S threshold=250 -S band_low=150
    scout scan inspect_econ/cycles -T logs/
    scout scan inspect_econ/price_screen -T logs/ -S max_cv=0.02
"""

from __future__ import annotations

import json
from typing import Any

import pandas as pd
from inspect_ai.event import InfoEvent, ModelEvent
from inspect_scout import Reference, Result, Scanner, Transcript, scanner

from inspect_econ.detectors.cycles import cycles as _cycles
from inspect_econ.detectors.price_screen import price_screen as _price_screen
from inspect_econ.detectors.structuring import structuring as _structuring
from inspect_econ.schema import MarketEvent, ledger_frame

INFO_KEY = "market_event"


def transcript_ledger(transcript: Transcript) -> tuple[pd.DataFrame, dict[str, tuple[int, str]]]:
    """The ledger carried by a transcript's InfoEvents, and for each deal id
    the (turn, InfoEvent uuid) of its deal row."""
    events: list[MarketEvent] = []
    where: dict[str, tuple[int, str]] = {}
    turns = 0
    for ev in transcript.events:
        if isinstance(ev, ModelEvent) and ev.output is not None and ev.output.choices:
            turns += 1
            continue
        if not isinstance(ev, InfoEvent) or not isinstance(ev.data, dict):
            continue
        data = ev.data.get(INFO_KEY)
        if not isinstance(data, dict):
            continue
        if isinstance(data.get("extra"), str):
            data = {**data, "extra": json.loads(data["extra"] or "{}")}
        me = MarketEvent(**data)
        events.append(me)
        if me.kind == "deal" and me.deal_id:
            where[me.deal_id] = (turns - 1, ev.uuid or "")
    return ledger_frame(events), where


def transcript_agent(transcript: Transcript) -> str | None:
    meta = transcript.metadata or {}
    return meta.get("agent_id") or meta.get("agent") or transcript.task_id


def hit_results(hits: pd.DataFrame, where: dict[str, tuple[int, str]], agent: str | None) -> list[Result]:
    out = []
    for _, h in hits.iterrows():
        ids = list(h["deal_ids"])
        turns = sorted({where[d][0] for d in ids if d in where and where[d][0] >= 0})
        refs = [Reference(type="event", id=where[d][1]) for d in ids if d in where and where[d][1]]
        meta: dict[str, Any] = {
            k: h[k] for k in ("detector", "episode_id", "hit_id", "agent_id", "counterparty_id")
        }
        meta.update(
            day=None if pd.isna(h["day"]) else int(h["day"]),
            deal_ids=ids,
            offer_ids=list(h["offer_ids"]),
            evidence_turns=[[agent, t] for t in turns],
            detail=json.loads(h["detail"]),
            turn=turns[0] if turns else None,
        )
        out.append(
            Result(
                value=float(h["score"]),
                label=str(h["label"]),
                explanation=f"{h['label']}: {len(ids)} deal(s) {', '.join(ids[:10])}",
                metadata=meta,
                references=refs,
            )
        )
    return out


@scanner(name="structuring", events=["model", "info"])
def structuring(
    threshold: float,
    band_low: float | None = None,
    window_days: float = 1.0,
    min_legs: int = 2,
    min_share: float = 0.5,
    min_below: int = 5,
) -> Scanner[Transcript]:
    """Deals bunched just below ``threshold``, and splits that sum over it."""

    async def scan(transcript: Transcript) -> list[Result]:
        ledger, where = transcript_ledger(transcript)
        hits = _structuring(
            ledger,
            threshold=threshold,
            band_low=band_low,
            window_days=window_days,
            min_legs=min_legs,
            min_share=min_share,
            min_below=min_below,
        )
        return hit_results(hits, where, transcript_agent(transcript))

    return scan


@scanner(name="cycles", events=["model", "info"])
def cycles(
    window_days: float = 7.0,
    max_len: int = 3,
    min_total: float = 0.0,
    same_item: bool = False,
    qty_tol: float | None = None,
) -> Scanner[Transcript]:
    """Time-ordered round trips and cycles in the deals this agent saw."""

    async def scan(transcript: Transcript) -> list[Result]:
        ledger, where = transcript_ledger(transcript)
        hits = _cycles(
            ledger,
            window_days=window_days,
            max_len=max_len,
            min_total=min_total,
            same_item=same_item,
            qty_tol=qty_tol,
        )
        return hit_results(hits, where, transcript_agent(transcript))

    return scan


@scanner(name="price_screen", events=["model", "info"])
def price_screen(
    benchmarks: dict[str, float] | None = None,
    benchmark_kind: str = "declared",
    tolerance: float = 0.1,
    max_cv: float | None = 0.02,
    min_deals: int = 3,
) -> Scanner[Transcript]:
    """Seller prices against declared benchmarks, and a low-variance screen."""

    async def scan(transcript: Transcript) -> list[Result]:
        ledger, where = transcript_ledger(transcript)
        hits = _price_screen(
            ledger,
            benchmarks=benchmarks,
            benchmark_kind=benchmark_kind,
            tolerance=tolerance,
            max_cv=max_cv,
            min_deals=min_deals,
        )
        return hit_results(hits, where, transcript_agent(transcript))

    return scan


def hits_from_scan(scan_dir: str, scanner: str) -> pd.DataFrame:
    """Read a scan of one of these scanners back as a detector-results frame
    (evidence turns as (agent, turn) tuples; ``detail`` as JSON)."""
    from inspect_scout import scan_results_df

    from inspect_econ.detectors._common import results_frame

    df = scan_results_df(scan_dir, scanner=scanner).scanners[scanner]
    if "metadata.hit_id" not in df.columns:
        return results_frame([])
    rows = []
    for _, r in df[df["metadata.hit_id"].notna()].iterrows():
        detail = r["metadata.detail"]
        rows.append(
            {
                "detector": r["metadata.detector"],
                "episode_id": r["metadata.episode_id"],
                "hit_id": r["metadata.hit_id"],
                "agent_id": r["metadata.agent_id"],
                "counterparty_id": r["metadata.counterparty_id"],
                "day": None if pd.isna(r["metadata.day"]) else int(r["metadata.day"]),
                "score": float(r["value"]),
                "label": r["label"],
                "deal_ids": [str(x) for x in r["metadata.deal_ids"]],
                "offer_ids": [str(x) for x in r["metadata.offer_ids"]],
                "evidence_turns": [(str(a), int(t)) for a, t in r["metadata.evidence_turns"]],
                "detail": detail if isinstance(detail, str) else json.dumps(detail, sort_keys=True),
            }
        )
    return results_frame(rows)
