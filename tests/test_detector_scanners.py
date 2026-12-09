"""Detectors as Scout scanners (resolved by registry name) and Transect layers."""

import pytest
from _evalfix import write_log

from inspect_econ.detectors import structuring
from inspect_econ.schema import MarketEvent, ledger_frame


def _deal(seq, minute, deal_id, total, buyer="B"):
    return MarketEvent(
        episode_id="ep",
        seq=seq,
        sim_time=minute,
        sim_time_unit="minute",
        day=int(minute // 1440),
        kind="deal",
        agent_id="A",
        counterparty_id=buyer,
        item="widget",
        qty=10,
        unit_price=total / 10,
        total=total,
        deal_id=deal_id,
    )


ITEMS = [
    "turn",  # turn 0
    "turn",  # turn 1
    _deal(1, 100, "d1", 120),  # follows turn 1
    "turn",  # turn 2
    _deal(2, 200, "d2", 130),  # follows turn 2
    _deal(3, 5000, "d3", 400),
    "turn",  # turn 3
]


def test_scout_scanner_by_registry_name(tmp_path):
    """``scout scan inspect_econ/structuring`` resolves through the entry point."""
    import subprocess
    import sys
    from pathlib import Path

    from inspect_econ.detectors.scanners import hits_from_scan

    log = write_log(tmp_path / "a.eval", "A", ITEMS)
    scans = tmp_path / "scans"
    scout = Path(sys.executable).parent / "scout"
    subprocess.run(
        [
            str(scout),
            "scan",
            "inspect_econ/structuring",
            "-T",
            log,
            "-S",
            "threshold=250",
            "--scans",
            str(scans),
            "--display",
            "none",
            "--max-processes",
            "1",
        ],
        check=True,
        cwd=tmp_path,
        env={**__import__("os").environ, "INSPECT_CACHE_DIR": str(tmp_path / "c")},
    )
    hits = hits_from_scan(str(next(scans.glob("scan_id=*"))), "structuring")
    split = hits[hits["label"] == "split"]
    assert len(split) == 1
    h = split.iloc[0]
    assert h["score"] == pytest.approx(250 / 250)
    assert h["deal_ids"] == ["d1", "d2"]
    # d1 follows turn 1, d2 follows turn 2 on A's turn axis
    assert h["evidence_turns"] == [("A", 1), ("A", 2)]


def test_transect_layer_from_hits():
    pytest.importorskip("transect")
    from transect.layers import validate_layers

    from inspect_econ.detectors.layers import structuring_layer

    ledger = ledger_frame([i for i in ITEMS if isinstance(i, MarketEvent)])
    layer = structuring_layer(ledger, threshold=250)
    validate_layers([layer])
    assert layer.name == "econ_structuring"
    assert layer.frame["deal_ids"].tolist() == ["d1, d2"]
    assert len(structuring(ledger, threshold=250)) == 1
