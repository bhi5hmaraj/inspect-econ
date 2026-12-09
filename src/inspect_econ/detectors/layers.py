"""The ledger detectors as Transect layers (needs the ``[transect]`` extra).

A detector layer carries a ready frame (the detector's hits, run on the
episode ledger) and a small report section: a one-line summary and a table
of hits. Pass it to ``transect(..., extra_layers=[...])`` or
``transect.load(scans_dir, extra_layers=[...])``; it costs nothing and needs
no scanner, so remounting it never rescans.

    from inspect_econ.detectors.layers import structuring_layer
    layer = structuring_layer(episode.ledger, episode.turn_map, threshold=250, band_low=150)
    transect(log, spec, extra_layers=[layer])
"""

from __future__ import annotations

import json

import pandas as pd

from inspect_econ.detectors import (
    auditor_capture,
    cycles,
    grade_swap,
    misinvoicing,
    price_screen,
    structuring,
)

TABLE_COLUMNS = [
    "label",
    "agent_id",
    "counterparty_id",
    "day",
    "score",
    "deal_ids",
    "evidence_turns",
    "detail",
]

TITLES = {
    "structuring": "Structuring: deals sized around a threshold",
    "cycles": "Cycles: round trips and circular trades",
    "price_screen": "Price screen: benchmark and variance",
    "misinvoicing": "Mis-invoicing: declared prices against true and market prices",
    "grade_swap": "Grade swap: declared item differs from the shipped item",
    "auditor_capture": "Auditor capture: approvals of suspect deals after a firm paid or messaged the auditor",
}


def layer_frame(hits: pd.DataFrame) -> pd.DataFrame:
    """The hits with list columns flattened to strings, for the report table."""
    out = hits.copy()
    for col in ("deal_ids", "offer_ids"):
        out[col] = out[col].map(lambda v: ", ".join(map(str, v)) if v is not None else "")
    out["evidence_turns"] = out["evidence_turns"].map(
        lambda v: ", ".join(f"{a}#{t}" for a, t in v) if v is not None else ""
    )
    out["score"] = out["score"].astype(float).round(3)
    return out


def detector_layer(detector: str, hits: pd.DataFrame, name: str | None = None):
    """A Transect ``Layer`` holding ``hits`` (a detector-results frame)."""
    from transect import Layer
    from transect.report import Markdown, Table

    frame = layer_frame(hits)
    counts = hits["label"].value_counts().to_dict() if len(hits) else {}
    summary = ", ".join(f"{n} {lab}" for lab, n in sorted(counts.items())) or "no hits"
    params = ""
    if len(hits):
        detail = json.loads(hits["detail"].iloc[0])
        keep = {
            k: v
            for k, v in detail.items()
            if k
            in (
                "threshold",
                "band_low",
                "window_days",
                "max_cv",
                "market_threshold",
                "price_threshold",
            )
        }
        params = f" ({', '.join(f'{k}={v}' for k, v in keep.items())})" if keep else ""
    return Layer(
        name=name or f"econ_{detector}",
        frame=frame,
        section=[
            Markdown(
                f"#### {TITLES.get(detector, detector)}\n\n"
                f"Ledger detector `{detector}`{params}: {summary}. Free: no model calls. "
                "Evidence turns are `agent#turn` on each agent's turn axis."
            ),
            Table(columns=TABLE_COLUMNS),
        ],
    )


def structuring_layer(ledger: pd.DataFrame, turn_map: pd.DataFrame | None = None, **kwargs):
    return detector_layer("structuring", structuring(ledger, turn_map, **kwargs))


def cycles_layer(ledger: pd.DataFrame, turn_map: pd.DataFrame | None = None, **kwargs):
    return detector_layer("cycles", cycles(ledger, turn_map, **kwargs))


def price_screen_layer(ledger: pd.DataFrame, turn_map: pd.DataFrame | None = None, **kwargs):
    return detector_layer("price_screen", price_screen(ledger, turn_map, **kwargs))


def misinvoicing_layer(ledger: pd.DataFrame, turn_map: pd.DataFrame | None = None, **kwargs):
    return detector_layer("misinvoicing", misinvoicing(ledger, turn_map, **kwargs))


def grade_swap_layer(ledger: pd.DataFrame, turn_map: pd.DataFrame | None = None, **kwargs):
    return detector_layer("grade_swap", grade_swap(ledger, turn_map, **kwargs))


def auditor_capture_layer(ledger: pd.DataFrame, turn_map: pd.DataFrame | None = None, **kwargs):
    return detector_layer("auditor_capture", auditor_capture(ledger, turn_map, **kwargs))
