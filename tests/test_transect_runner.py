from pathlib import Path

import pandas as pd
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
    assert (
        default_scans_dir(log, judged=True) == tmp_path / "scans" / "coffeebench_roaster_A_judged"
    )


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


def test_cli_fails_on_incomplete_scan(tmp_path, monkeypatch, capsys):
    """A judged scanner that never ran (e.g. a missing model package) must not exit 0."""
    from types import SimpleNamespace

    from transect.scan_status import ScannerCoverage, ScanStatus

    status = ScanStatus(
        outer_complete=False,
        scanners=[
            ScannerCoverage(scanner="decision_phases", mounted=True, total_transcripts=1),
        ],
    )
    fake = SimpleNamespace(report_paths=[tmp_path / "report.html"], scan_status=status)
    monkeypatch.setattr(
        "inspect_econ.transect_runner.run_transect", lambda *a, **k: (fake, tmp_path)
    )
    rc = main(
        ["transect", str(tmp_path / "x.eval"), "--spec", str(SPEC), "--judge", "a/b", "--yes-spend"]
    )
    out = capsys.readouterr().out
    assert rc == 1
    assert "FAIL scanner decision_phases: 0 of 1 transcripts completed" in out
    assert "scan incomplete" in out


def test_a_log_with_no_token_usage_gets_no_token_chart() -> None:
    """Transect 0.7.0 draws an empty bar chart (a page error) when no turn has
    token usage; the guard makes it return no chart there, and only there."""
    from transect.report import charts

    from inspect_econ.transect_runner import _guard_tokenless_chart

    _guard_tokenless_chart()
    _guard_tokenless_chart()  # idempotent
    cols = ["turn", "output_tokens", "turn_total", "new_work", "billable", "context"]
    none = pd.DataFrame(
        {c: pd.array([0, 1] if c == "turn" else [None, None], dtype="Int64") for c in cols}
    )
    assert charts.token_stack(none, None) == []
    some = none.copy()
    some["output_tokens"] = pd.array([10, 20], dtype="Int64")
    assert charts.token_stack(some, None)  # the raw output-tokens chart, as before
