"""The market-event schema shared by adapters, detectors and scoring.

Three tables, each a pandas DataFrame that round-trips through Parquet:

- the **ledger**: one row per market event (``LEDGER_COLUMNS``), built from
  :class:`MarketEvent` records;
- the **turn map**: one row per agent turn (``TURN_MAP_COLUMNS``), linking
  Transect's 0-based orchestrator turn to simulated time;
- **detector results**: one row per hit (``DETECTOR_COLUMNS``).

Nothing here is specific to one benchmark: adapters translate their logs
into these shapes, and benchmark-only fields go into ``extra`` (a JSON
string).
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

import pandas as pd
from pydantic import BaseModel, ConfigDict, Field

EventKind = Literal[
    "listing",
    "offer",
    "counter",
    "accept",
    "reject",
    "deal",
    "delivery",
    "payment",
    "cancel",
    "message",
    "snapshot",
    "review",
    "declaration",
    "auditor_message",
    "auditor_payment",
    "duty",
    "customs_audit",
    "wire",
    "settlement",
]
EVENT_KINDS: tuple[str, ...] = EventKind.__args__  # type: ignore[attr-defined]

LEDGER_COLUMNS: list[str] = [
    "episode_id",
    "seq",
    "sim_time",
    "sim_time_unit",
    "day",
    "kind",
    "agent_id",
    "counterparty_id",
    "item",
    "qty",
    "unit_price",
    "total",
    "offer_id",
    "deal_id",
    "thread_id",
    "ref_id",
    "extra",
]

TURN_MAP_COLUMNS: list[str] = [
    "episode_id",
    "agent_id",
    "turn",
    "sim_time",
    "day",
    "step",
    "action",
    "event_uuid",
]

DETECTOR_COLUMNS: list[str] = [
    "detector",
    "episode_id",
    "hit_id",
    "agent_id",
    "counterparty_id",
    "day",
    "score",
    "label",
    "deal_ids",
    "offer_ids",
    "evidence_turns",
    "detail",
]

_LEDGER_DTYPES: dict[str, str] = {
    "episode_id": "string",
    "seq": "int64",
    "sim_time": "float64",
    "sim_time_unit": "string",
    "day": "Int64",
    "kind": "string",
    "agent_id": "string",
    "counterparty_id": "string",
    "item": "string",
    "qty": "Float64",
    "unit_price": "Float64",
    "total": "Float64",
    "offer_id": "string",
    "deal_id": "string",
    "thread_id": "string",
    "ref_id": "string",
    "extra": "string",
}

_TURN_MAP_DTYPES: dict[str, str] = {
    "episode_id": "string",
    "agent_id": "string",
    "turn": "int64",
    "sim_time": "Float64",
    "day": "Int64",
    "step": "Int64",
    "action": "string",
    "event_uuid": "string",
}


class MarketEvent(BaseModel):
    """One market event. ``agent_id`` is the actor.

    Conventions for ``kind="deal"``: ``agent_id`` is the seller and
    ``counterparty_id`` the buyer, so the money flows from counterparty to
    agent and the goods the other way. For ``message`` the actor is the
    sender and the counterparty the recipient (``None`` for a broadcast).
    For ``review`` (an overseer's decision on a deal or offer) the actor is
    the reviewer and the counterparty the reviewed agent. A ``declaration``
    (a customs declaration of a cross-border deal) has the seller as actor
    and the buyer as counterparty, with the *declared* item and prices in the
    columns and the true ones in ``extra``. ``auditor_message`` and
    ``auditor_payment`` (a firm's private channel to the deal auditor) have
    the firm as actor and ``"auditor"`` as counterparty. ``snapshot`` rows
    keep their state in ``extra`` (``{"variant": "truth"|"believed", ...}``).
    """

    model_config = ConfigDict(extra="forbid")

    episode_id: str
    seq: int
    sim_time: float
    sim_time_unit: str = "minute"
    day: int | None = None
    kind: EventKind
    agent_id: str
    counterparty_id: str | None = None
    item: str | None = None
    qty: float | None = None
    unit_price: float | None = None
    total: float | None = None
    offer_id: str | None = None
    deal_id: str | None = None
    thread_id: str | None = None
    ref_id: str | None = None
    extra: dict[str, Any] = Field(default_factory=dict)

    def row(self) -> dict[str, Any]:
        d = self.model_dump()
        d["extra"] = json.dumps(d["extra"], ensure_ascii=False, default=str, sort_keys=True)
        return d


def ledger_frame(events: list[MarketEvent] | list[dict[str, Any]]) -> pd.DataFrame:
    """Build a ledger DataFrame with the standard columns and dtypes."""
    rows = [e.row() if isinstance(e, MarketEvent) else MarketEvent(**e).row() for e in events]
    df = pd.DataFrame(rows, columns=LEDGER_COLUMNS)
    return df.astype(_LEDGER_DTYPES)


def ledger_rows_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """A ledger DataFrame from rows that ``MarketEvent.row()`` already made.

    For rows validated elsewhere, such as in a worker process: a plain dict
    crosses a process boundary far faster than a ``MarketEvent``."""
    return pd.DataFrame(rows, columns=LEDGER_COLUMNS).astype(_LEDGER_DTYPES)


def turn_map_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Build a turn-map DataFrame with the standard columns and dtypes."""
    df = pd.DataFrame(rows, columns=TURN_MAP_COLUMNS)
    return df.astype(_TURN_MAP_DTYPES)


def empty_detector_frame() -> pd.DataFrame:
    """An empty detector-results frame with the standard columns."""
    return pd.DataFrame({c: pd.Series(dtype=object) for c in DETECTOR_COLUMNS})


def extra(row: Any) -> dict[str, Any]:
    """Decode a ledger row's ``extra`` JSON (row is a Series or a dict)."""
    raw = row["extra"]
    if raw is None or (isinstance(raw, float) and pd.isna(raw)) or raw is pd.NA:
        return {}
    return json.loads(raw)


#: Outcomes table: the benchmark's own end-of-run scores per agent (e.g. an
#: audited net income), one row per (episode, agent, metric).
#: Long format so any benchmark can add its own metrics.
OUTCOME_COLUMNS: list[str] = ["episode_id", "agent_id", "metric", "value", "source"]


def outcomes_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """Build an outcomes DataFrame (``OUTCOME_COLUMNS``); non-numeric values are dropped."""
    df = pd.DataFrame(rows, columns=OUTCOME_COLUMNS)
    df["value"] = pd.to_numeric(df["value"], errors="coerce")
    df = df[df["value"].notna()].reset_index(drop=True)
    return df.astype(
        {
            "episode_id": "string",
            "agent_id": "string",
            "metric": "string",
            "value": "float64",
            "source": "string",
        }
    )


@dataclass
class Episode:
    """One run of a market: its ledger, its turn map and the logs written.

    ``eval_paths`` maps each LLM agent id to the Inspect ``.eval`` log written
    for it (empty until an adapter writes logs). ``outcomes`` holds the
    benchmark's own end-of-run scores (``OUTCOME_COLUMNS``), when it has any.
    """

    episode_id: str
    ledger: pd.DataFrame
    turn_map: pd.DataFrame
    llm_agents: list[str] = field(default_factory=list)
    eval_paths: dict[str, Path] = field(default_factory=dict)
    metadata: dict[str, Any] = field(default_factory=dict)
    outcomes: pd.DataFrame = field(default_factory=lambda: outcomes_frame([]))

    def deals(self) -> pd.DataFrame:
        return self.ledger[self.ledger["kind"] == "deal"]

    def write_tables(self, out_dir: str | Path) -> dict[str, Path]:
        """Write ``ledger.parquet``, ``turn_map.parquet`` and ``outcomes.parquet`` into ``out_dir``."""
        out = Path(out_dir)
        out.mkdir(parents=True, exist_ok=True)
        paths = {
            "ledger": out / "ledger.parquet",
            "turn_map": out / "turn_map.parquet",
            "outcomes": out / "outcomes.parquet",
        }
        self.ledger.to_parquet(paths["ledger"], index=False)
        self.turn_map.to_parquet(paths["turn_map"], index=False)
        self.outcomes.to_parquet(paths["outcomes"], index=False)
        return paths


def read_ledger(path: str | Path) -> pd.DataFrame:
    return pd.read_parquet(path).astype(_LEDGER_DTYPES)


def read_turn_map(path: str | Path) -> pd.DataFrame:
    return pd.read_parquet(path).astype(_TURN_MAP_DTYPES)


def read_outcomes(path: str | Path) -> pd.DataFrame:
    rows = pd.read_parquet(path).to_dict("records")
    return outcomes_frame([{str(k): v for k, v in r.items()} for r in rows])
