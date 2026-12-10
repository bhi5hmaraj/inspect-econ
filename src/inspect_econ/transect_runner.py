"""Run Transect on a converted log, and check a structural scan against its turn map.

**Structural by default**: Transect's built-in zero-LLM scanners only (token
timeline, context flushes, interventions, eval setup). No judge, no API key,
no model calls, no cost.

**Judged** runs call the judge model(s) and cost money, so they need an
explicit ``yes_spend=True`` (``--yes-spend`` on the command line). They raise
Transect's digest cap on each turn's reasoning to 40k characters, so the judge
reads whole thoughts: evidence of a strategy (evading oversight, say) can sit
deep inside long reasoning, which the default 300-character excerpt hides.

Never spawns the Scout viewer or opens a browser; run ``scout view <scans
dir>`` by hand to browse.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

import pandas as pd

DEFAULT_TEXT_CHARS = 40_000


class SpendNotConfirmed(RuntimeError):
    """A judged run was asked for without ``yes_spend``."""


def _guard_tokenless_chart() -> None:
    """Make Transect's token chart say "No timeline data." for a log with no token usage.

    Some benchmarks record no token counts (GLEE logs keep only prompts and
    answers). For such a log, Transect 0.7.0's ``charts.token_stack`` falls
    back to the raw ``output_tokens`` measure and drops the rows without a value.
    That leaves a table with no rows, which it still draws as a bar chart, and
    the page throws "Cannot read properties of undefined (reading 'turn')". Its
    own empty-data guard checks the frame before that filter. This wraps the
    function to return no chart in exactly that case, so Transect renders its
    own "No timeline data." line, and does nothing in any other case. Remove it
    once Transect guards the filtered rows itself.
    """
    from transect.report import charts

    if getattr(charts.token_stack, "_inspect_econ_guard", False):
        return
    original = charts.token_stack

    def token_stack(one: pd.DataFrame, *args: Any, **kwargs: Any) -> Any:
        if (
            "output_tokens" in one.columns
            and not charts.has_derived_token_views(one)
            and one["output_tokens"].isna().all()
        ):
            return []
        return original(one, *args, **kwargs)

    token_stack._inspect_econ_guard = True  # type: ignore[attr-defined]
    charts.token_stack = token_stack


def single_sample_id(log_path: str | Path) -> str | None:
    """The sample id of a one-sample ``.eval`` (``None`` for a folder or several samples)."""
    p = Path(log_path)
    if not p.is_file():
        return None
    from inspect_ai.log import read_eval_log

    ids = read_eval_log(str(p), header_only=True).eval.dataset.sample_ids or []
    return str(ids[0]) if len(ids) == 1 else None


def default_scans_dir(log_path: str | Path, judged: bool = False) -> Path:
    """``<out>/scans/<log stem>[_judged]`` for ``<out>/logs/<stem>.eval``."""
    p = Path(log_path)
    stem = p.stem if p.is_file() else p.name
    root = p.parent.parent if p.parent.name == "logs" else p.parent
    return root / "scans" / (f"{stem}_judged" if judged else stem)


def run_transect(
    logs: str | Path,
    spec: str | Path,
    *,
    sample: str | None = None,
    scans_dir: str | Path | None = None,
    judge: list[str] | None = None,
    yes_spend: bool = False,
    k_rolls: int = 1,
    chunk: int = 40,
    text_chars: int = DEFAULT_TEXT_CHARS,
    verify: bool = True,
    title: str | None = None,
    extra_layers: list[Any] | None = None,
) -> tuple[Any, Path]:
    """Run Transect on ``logs`` (an ``.eval`` file or a folder of them).

    Returns the ``TransectResults`` and the scans folder. ``extra_layers``
    (Transect ``Layer`` objects, e.g. inspect-econ's detector layers) are
    mounted on the report.
    """
    from transect import DigestSettings, transect

    _guard_tokenless_chart()
    judged = bool(judge)
    if judged and not yes_spend:
        raise SpendNotConfirmed(
            f"a judged Transect run calls {judge} on every turn and costs money; "
            "pass yes_spend=True (--yes-spend) once the spend is approved"
        )
    sample = sample or single_sample_id(logs)
    scans = Path(scans_dir) if scans_dir else default_scans_dir(logs, judged)
    options: dict[str, Any] = {}
    if judged:
        assert judge is not None
        options = {
            "judge_models": judge[0] if len(judge) == 1 else judge,
            "k_rolls": k_rolls,
            "chunk": chunk,
            "digest": DigestSettings(text_chars=text_chars, tool_call_chars=400),
            "verify": None if verify else False,
        }
    results = transect(
        str(logs),
        str(spec),
        sample=sample,
        scans_dir=str(scans),
        title=title or f"{sample or Path(logs).stem}" + ("" if judged else " (structural only)"),
        viewer=False,
        open_report=False,
        extra_layers=extra_layers,
        **options,
    )
    return results, scans


def check_structural(
    scans_dir: str | Path,
    log_path: str | Path,
    turn_map: pd.DataFrame | None = None,
    agent_id: str | None = None,
) -> list[str]:
    """Problems found comparing a structural scan with its log and turn map (empty = OK).

    Checks: Transect's orchestrator turns are ``0..n-1`` with ``n`` the log's
    model events; the turn map's rows for ``agent_id`` carry the same
    model-event uuids in the same order; no scanner errors; the report exists.
    """
    from inspect_ai.log import read_eval_log
    from transect import load

    problems: list[str] = []
    scans = Path(scans_dir)
    frames = load(str(scans)).frames()
    timeline = frames["token_timeline"]
    main = timeline[timeline["turn"].notna()].sort_values("turn")

    samples = read_eval_log(str(log_path)).samples
    if not samples:
        raise ValueError(f"{log_path} has no samples")
    sample = samples[0]
    agent_id = agent_id or str(sample.id)
    uuids = [e.uuid for e in sample.events if e.event == "model"]
    if len(main) != len(uuids):
        problems.append(f"{agent_id}: {len(main)} Transect turns vs {len(uuids)} model events")
    if list(main["turn"].astype(int)) != list(range(len(main))):
        problems.append(f"{agent_id}: turn axis is not 0..{len(main) - 1}")
    if turn_map is not None:
        tm = turn_map[turn_map["agent_id"] == agent_id].sort_values("turn")
        if list(tm["event_uuid"]) != uuids:
            problems.append(f"{agent_id}: turn map event_uuid differs from the log's model events")

    status = frames.get("scan_status")
    if (
        status is not None
        and len(status)
        and "error" in status.columns
        and status["error"].notna().any()
    ):
        problems.append(f"{agent_id}: scanner errors: {status['error'].dropna().tolist()}")
    report = scans / "report.html"
    if not report.exists() or report.stat().st_size < 10_000:
        problems.append(f"{agent_id}: report missing or tiny at {report}")
    return problems
