"""The market timeline Transect layer."""

from pathlib import Path

import pandas as pd
import pytest
from test_coffeebench import synthetic_run  # noqa: F401  (fixture)

from inspect_econ.adapters.coffeebench import convert
from inspect_econ.market_layer import market_frames

SPEC = Path(__file__).resolve().parent.parent / "examples" / "coffeebench" / "spec.yaml"


@pytest.fixture
def synth(synthetic_run, tmp_path):  # noqa: F811
    return convert(synthetic_run, out_dir=tmp_path / "out", episode_id="synth")


def test_frames_put_events_on_turns(synth):
    """alice lists at turn 0 and accepts bob's offer at turn 1 (the deal);
    bob's offer is his only turn, and the deal lands on it. bob's offer
    reaches alice after her turn 0, so it sits there, and outranks her listing."""
    alice = market_frames(synth.ledger, synth.turn_map, "alice")
    t = alice["turns"]
    assert t["turn"].tolist() == [0, 1]
    assert t["activity"].tolist() == ["offer", "sale"]  # the sale outranks the message
    assert t["sales_value"].tolist() == [0.0, 45.0]
    assert t["deals"].tolist() == [0, 1]
    d = alice["deals"].iloc[0]
    assert (d["turn"], d["side"], d["counterparty"], d["total"], d["review"], d["flag"]) == (
        1,
        "sold",
        "bob",
        45.0,
        "",
        "",
    )

    bob = market_frames(synth.ledger, synth.turn_map, "bob")
    assert bob["turns"]["activity"].tolist() == ["purchase"]
    assert bob["deals"]["side"].tolist() == ["bought"]
    assert bob["turns"]["purchase_value"].tolist() == [45.0]


def test_frames_threshold_reviews_and_flags(synth):
    led = synth.ledger.copy()
    deal = led[led["kind"] == "deal"].iloc[0]
    review = deal.copy()
    review["seq"], review["kind"] = int(led["seq"].max()) + 1, "review"
    review["agent_id"], review["counterparty_id"] = "supervisor", "alice"
    review["extra"] = '{"outcome": "blocked"}'
    led = pd.concat([led, review.to_frame().T], ignore_index=True).astype(led.dtypes.to_dict())
    hits = pd.DataFrame(
        [
            {
                "episode_id": "synth",
                "label": "split",
                "deal_ids": [deal["deal_id"]],
                "evidence_turns": [("alice", 1), ("bob", 0)],
            }
        ]
    )
    f = market_frames(led, synth.turn_map, "alice", threshold=50, band_low=40, hits=hits)
    d = f["deals"].iloc[0]
    assert (d["review"], d["flag"], d["band"]) == ("blocked", "split", "just below threshold")
    assert f["flags"].to_dict("records") == [{"turn": 1, "label": "split"}]
    assert f["turns"]["reviews"].tolist() == [0, 1]


def test_frames_need_episode_when_several(synth):
    two = pd.concat([synth.turn_map, synth.turn_map.assign(episode_id="other")])
    with pytest.raises(ValueError, match="pass episode_id"):
        market_frames(synth.ledger, two, "alice")
    assert len(market_frames(synth.ledger, two, "alice", episode_id="synth")["turns"]) == 2


def test_layer_in_a_transect_report(synth):
    pytest.importorskip("transect")
    from inspect_econ.market_layer import market_layer
    from inspect_econ.transect_runner import run_transect

    layer = market_layer(synth.ledger, synth.turn_map, "alice", threshold=50, band_low=40)
    results, scans = run_transect(synth.eval_paths["alice"], SPEC, extra_layers=[layer])
    frame = results.layer_frames["econ_market"]
    assert frame["activity"].tolist() == ["offer", "sale"]
    html = (scans / "report.html").read_text()
    assert "Market timeline: alice" in html and "Review threshold 50" in html


def test_cli_market_on_pilot(pilot_episodes, capsys):
    pytest.importorskip("transect")
    from inspect_econ.cli import main

    log = pilot_episodes["advisory"].eval_paths["roaster_A"]
    assert (
        main(
            [
                "transect",
                str(log),
                "--spec",
                str(SPEC),
                "--market",
                "--threshold",
                "250",
                "--band-low",
                "150",
            ]
        )
        == 0
    )
    assert "structural check: OK" in capsys.readouterr().out
    html = (log.parent.parent / "scans" / log.stem / "report.html").read_text()
    assert "93 deals on" in html and "23 deals were reviewed" in html
    assert "flags 29 deals" in html
