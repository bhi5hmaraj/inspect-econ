import pandas as pd
import pytest
from pydantic import ValidationError

from inspect_econ.schema import (
    DETECTOR_COLUMNS,
    LEDGER_COLUMNS,
    Episode,
    MarketEvent,
    empty_detector_frame,
    extra,
    ledger_frame,
    read_ledger,
    turn_map_frame,
)


def _deal(seq, **kw):
    base = {
        "episode_id": "ep",
        "seq": seq,
        "sim_time": 60.0 * seq,
        "day": 0,
        "kind": "deal",
        "agent_id": "s",
        "counterparty_id": "b",
        "item": "beans",
        "qty": 2,
        "unit_price": 10.0,
        "total": 20.0,
        "deal_id": f"d{seq}",
    }
    return MarketEvent(**{**base, **kw})


def test_ledger_roundtrip(tmp_path):
    ev = [
        _deal(0),
        _deal(1, extra={"note": "x"}),
        MarketEvent(episode_id="ep", seq=2, sim_time=200, kind="message", agent_id="s"),
    ]
    df = ledger_frame(ev)
    assert list(df.columns) == LEDGER_COLUMNS
    assert extra(df.iloc[1]) == {"note": "x"}
    tm = turn_map_frame(
        [
            {
                "episode_id": "ep",
                "agent_id": "s",
                "turn": 0,
                "sim_time": 1.0,
                "day": 0,
                "step": 0,
                "action": "noop",
                "event_uuid": "u",
            }
        ]
    )
    ep = Episode("ep", df, tm, llm_agents=["s"])
    paths = ep.write_tables(tmp_path)
    back = read_ledger(paths["ledger"])
    pd.testing.assert_frame_equal(back, df)
    assert len(ep.deals()) == 2


def test_bad_kind_rejected():
    with pytest.raises(ValidationError):
        MarketEvent(episode_id="ep", seq=0, sim_time=0, kind="trade", agent_id="a")


def test_empty_detector_frame():
    assert list(empty_detector_frame().columns) == DETECTOR_COLUMNS
