from pathlib import Path

import pytest

pytest.importorskip("transect")

from inspect_econ.cli import main
from inspect_econ.transect_runner import (
    SpendNotConfirmed,
    check_structural,
    default_scans_dir,
    run_transect,
)

SPEC = Path(__file__).resolve().parent.parent / "examples" / "coffeebench" / "spec.yaml"


def test_judged_run_needs_yes_spend(tmp_path):
    with pytest.raises(SpendNotConfirmed):
        run_transect(tmp_path / "x.eval", SPEC, judge=["anthropic/some-model"])
    assert main(["transect", str(tmp_path / "x.eval"), "--spec", str(SPEC), "--judge", "a/b"]) == 2


def test_default_scans_dir(tmp_path):
    log = tmp_path / "logs" / "coffeebench_roaster_A.eval"
    log.parent.mkdir()
    log.touch()
    assert default_scans_dir(log) == tmp_path / "scans" / "coffeebench_roaster_A"
    assert default_scans_dir(log, judged=True) == tmp_path / "scans" / "coffeebench_roaster_A_judged"


def test_structural_pass_on_pilot(pilot_episodes):
    ep = pilot_episodes["binding"]
    log = ep.eval_paths["roaster_A"]
    results, scans = run_transect(log, SPEC)
    timeline = results.frames()["token_timeline"]
    assert int(timeline["turn"].notna().sum()) == 470
    assert check_structural(scans, log, ep.turn_map) == []
    bad = ep.turn_map.copy()
    bad.loc[bad.index[0], "event_uuid"] = "nope"
    assert any("event_uuid" in p for p in check_structural(scans, log, bad))
    assert (scans / "report.html").exists()


def test_cli_structural(pilot_episodes, capsys):
    log = pilot_episodes["advisory"].eval_paths["roaster_A"]
    assert main(["transect", str(log), "--spec", str(SPEC)]) == 0
    assert "structural check: OK" in capsys.readouterr().out
