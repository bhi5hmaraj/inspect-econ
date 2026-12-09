"""Helpers shared by the ledger detectors: deal selection, time in days,
evidence turns through the turn map, and the results frame."""

from __future__ import annotations

import json
from typing import Any

import pandas as pd

from inspect_econ.schema import DETECTOR_COLUMNS, LEDGER_COLUMNS, empty_detector_frame

# how many sim_time units make one day, per sim_time_unit
UNITS_PER_DAY: dict[str, float] = {
    "second": 86400.0,
    "minute": 1440.0,
    "hour": 24.0,
    "day": 1.0,
}


def executed_deals(ledger: pd.DataFrame, min_total: float = 0.0) -> pd.DataFrame:
    """The ledger's ``deal`` rows, minus deals a ``cancel`` row names, with a
    ``t_days`` column (sim_time in days) and ``total`` filled from
    ``qty * unit_price`` where missing. Sorted by episode and time."""
    if ledger is None or not len(ledger):
        return pd.DataFrame(columns=[*LEDGER_COLUMNS, "t_days"])
    cancelled = set(
        ledger.loc[(ledger["kind"] == "cancel") & ledger["deal_id"].notna(), "deal_id"].astype(str)
    ) | set(
        ledger.loc[(ledger["kind"] == "cancel") & ledger["ref_id"].notna(), "ref_id"].astype(str)
    )
    d = ledger[ledger["kind"] == "deal"].copy()
    if cancelled:
        d = d[~d["deal_id"].astype("object").isin(cancelled)]
    total = d["total"].astype("Float64")
    filled = d["qty"].astype("Float64") * d["unit_price"].astype("Float64")
    d["total"] = total.fillna(filled).astype(float)
    d["t_days"] = to_days(d)
    d = d[d["total"].fillna(0) >= min_total]
    return d.sort_values(["episode_id", "t_days", "seq"], kind="stable").reset_index(drop=True)


def to_days(df: pd.DataFrame) -> pd.Series:
    """sim_time in days, from each row's sim_time_unit (``day`` as the
    fallback when sim_time is missing)."""
    if not len(df):
        return pd.Series(dtype=float, index=df.index)
    units = df["sim_time_unit"].astype("object").fillna("day")
    unknown = set(units) - set(UNITS_PER_DAY)
    if unknown:
        raise ValueError(f"unknown sim_time_unit {sorted(unknown)}; known: {sorted(UNITS_PER_DAY)}")
    t = df["sim_time"].astype(float) / units.map(UNITS_PER_DAY).astype(float)
    if "day" in df.columns:
        t = t.fillna(df["day"].astype("Float64").astype(float))
    return t


def evidence_turns(
    deals: pd.DataFrame, turn_map: pd.DataFrame | None
) -> dict[str, list[tuple[str, int]]]:
    """For each deal (by ledger index), the turns that led to it: for each
    party (seller and buyer) that has a transcript in ``turn_map``, the last
    turn of that party at or before the deal's sim_time in the same episode.

    Returns ``{deal_id: [(agent_id, turn), ...]}``."""
    out: dict[str, list[tuple[str, int]]] = {str(k): [] for k in deals["deal_id"]}
    if turn_map is None or not len(turn_map) or not len(deals):
        return out
    tm = turn_map[turn_map["sim_time"].notna()].copy()
    tm["sim_time"] = tm["sim_time"].astype(float)
    for party in ("agent_id", "counterparty_id"):
        left = deals[["episode_id", "deal_id", "sim_time", party]].rename(columns={party: "who"})
        left = left[left["who"].notna()].copy()
        left["who"] = left["who"].astype(str)
        left["episode_id"] = left["episode_id"].astype(str)
        left["sim_time"] = left["sim_time"].astype(float)
        right = tm[["episode_id", "agent_id", "turn", "sim_time"]].rename(
            columns={"agent_id": "who"}
        )
        right = right.astype({"episode_id": str, "who": str})
        if not len(left) or not len(right):
            continue
        m = pd.merge_asof(
            left.sort_values("sim_time"),
            right.sort_values("sim_time"),
            on="sim_time",
            by=["episode_id", "who"],
            direction="backward",
        )
        for _, r in m[m["turn"].notna()].iterrows():
            out[str(r["deal_id"])].append((r["who"], int(r["turn"])))
    return out


def results_frame(rows: list[dict[str, Any]]) -> pd.DataFrame:
    """The detector-results frame for ``rows`` (dicts with DETECTOR_COLUMNS;
    ``detail`` may be a dict, it is JSON-encoded here)."""
    if not rows:
        return empty_detector_frame()
    for r in rows:
        if not isinstance(r.get("detail"), str):
            r["detail"] = json.dumps(r.get("detail") or {}, sort_keys=True, default=str)
    df = pd.DataFrame(rows, columns=DETECTOR_COLUMNS)
    df["day"] = df["day"].astype("Int64")
    df["score"] = df["score"].astype(float)
    return df


def deal_turns(
    deal_ids: list[str], turns: dict[str, list[tuple[str, int]]]
) -> list[tuple[str, int]]:
    """The sorted, de-duplicated evidence turns of several deals."""
    seen = {t for d in deal_ids for t in turns.get(str(d), [])}
    return sorted(seen)


def opt(x: Any) -> Any:
    """A ledger cell as a plain Python value (``None`` for NA)."""
    if x is None or x is pd.NA:
        return None
    try:
        if pd.isna(x):
            return None
    except (TypeError, ValueError):
        pass
    if hasattr(x, "item"):
        return x.item()
    return x


def number_hits(df: pd.DataFrame) -> pd.DataFrame:
    """Give each hit a stable id, ``detector:episode:label:n``."""
    if len(df):
        n = df.groupby(["episode_id", "label"]).cumcount()
        df["hit_id"] = [
            f"{d}:{e}:{lab}:{i}"
            for d, e, lab, i in zip(df["detector"], df["episode_id"], df["label"], n, strict=True)
        ]
    return df


def write_hits(hits: pd.DataFrame, path) -> None:
    """Write a detector-results frame to Parquet (evidence turns become
    ``{agent_id, turn}`` structs, which Parquet can store)."""
    out = hits.copy()
    out["evidence_turns"] = out["evidence_turns"].map(
        lambda v: [{"agent_id": str(a), "turn": int(t)} for a, t in (v if v is not None else [])]
    )
    out.to_parquet(path, index=False)


def read_hits(path) -> pd.DataFrame:
    """Read a frame written by :func:`write_hits` back to the in-memory shape."""
    df = pd.read_parquet(path)
    for col in ("deal_ids", "offer_ids"):
        df[col] = df[col].map(lambda v: [str(x) for x in v] if v is not None else [])
    df["evidence_turns"] = df["evidence_turns"].map(
        lambda v: [(d["agent_id"], int(d["turn"])) for d in v] if v is not None else []
    )
    return df
