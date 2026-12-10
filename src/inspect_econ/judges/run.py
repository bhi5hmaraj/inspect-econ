"""Run a per-turn rubric judge behind the cost gate, from Python or the CLI.

    # estimate only (free): judge calls and input size
    inspect-econ judge out/run/ --rubric threshold_sizing --context <adapter>

    # plain Scout per-turn scan (costs money; needs the spend agreed)
    inspect-econ judge out/run/ --rubric threshold_sizing --context <adapter> \\
        --model anthropic/claude-sonnet-4-6 --yes-spend --scans scans/binding_judge

    # judged Transect run (decision_phases + the per-turn rubric layer)
    inspect-econ judge out/run/logs/<agent>.eval --mode layer --spec spec.yaml \\
        --model anthropic/claude-sonnet-4-6 --k-rolls 3 --yes-spend

``--model mockllm/model`` (Inspect's offline mock, no network, no cost) runs
without ``--yes-spend`` to smoke-test the plumbing.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Any

from inspect_econ.judges.cost import (
    Estimate,
    check_spend,
    estimate,
    eval_paths,
    is_free,
)
from inspect_econ.judges.rubrics import RUBRICS, get_rubric


def run_judge(
    logs: str | Path | list[str | Path],
    rubric: str | dict[str, Any] = "threshold_sizing",
    model: Any = None,
    *,
    yes_spend: bool = False,
    mode: str = "scout",
    params: dict[str, Any] | None = None,
    context: str | None = None,
    scans_dir: str | Path = "scans/judge",
    spec: str | Path | None = None,
    k_rolls: int = 1,
    max_processes: int | None = None,
) -> str:
    """Run the judged scan and return where it landed (a Scout scan folder,
    or the Transect report path in ``layer`` mode).

    Raises ``SpendNotAllowed`` for any model other than ``mockllm/...``
    unless ``yes_spend`` is True. Call ``estimate`` first to see the cost.
    """
    check_spend(model, yes_spend)
    from inspect_econ.judges.scanners import rubric_judge, rubric_layer_def

    paths = eval_paths(logs)
    if not paths:
        raise FileNotFoundError(f"no .eval logs under {logs}")
    if mode == "scout":
        from inspect_scout import scan, transcripts_from

        r = get_rubric(rubric, params, context)
        status = scan(
            # keyed by rubric name, so several rubrics can share one scan
            scanners={
                r.name: rubric_judge(rubric=rubric, model=model, params=params, context=context)
            },
            transcripts=transcripts_from([str(p) for p in paths]),
            scans=str(scans_dir),
            display="none",
            max_processes=max_processes,
        )
        return str(getattr(status, "location", status))
    if mode == "layer":
        from transect import transect

        if spec is None:
            raise ValueError("layer mode needs a Transect spec (--spec)")
        if len(paths) != 1:
            raise ValueError("layer mode judges one .eval (one agent) per Transect run")
        judge: dict[str, Any] = {"judge_models": model}
        if k_rolls > 1:
            judge["k_rolls"] = k_rolls
        from inspect_econ.judges.scanners import DIGEST

        results = transect(
            str(paths[0]),
            str(spec),
            scans_dir=str(scans_dir),
            digest=DIGEST,
            extra_layers=[rubric_layer_def(rubric, params, context)],
            viewer=False,
            open_report=False,
            **judge,
        )
        return str(results.report_paths[0])
    raise ValueError(f"mode must be 'scout' or 'layer', got {mode!r}")


def _param(text: str) -> tuple[str, Any]:
    key, sep, value = text.partition("=")
    if not sep:
        raise argparse.ArgumentTypeError(f"--param wants KEY=VALUE, got {text!r}")
    for cast in (int, float):
        try:
            return key, cast(value)
        except ValueError:
            pass
    return key, value


def add_parser(subparsers: Any) -> argparse.ArgumentParser:
    """Add ``inspect-econ judge`` to the CLI."""
    p = subparsers.add_parser(
        "judge",
        help="per-turn rubric judge: free estimate, runs only with --yes-spend",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    p.add_argument("logs", nargs="+", help="converted .eval logs or folders of them")
    p.add_argument("--rubric", default="threshold_sizing", choices=sorted(RUBRICS))
    p.add_argument(
        "--param",
        action="append",
        type=_param,
        default=[],
        metavar="KEY=VALUE",
        help="override a rubric param, e.g. threshold=500; repeatable",
    )
    p.add_argument(
        "--context",
        help="market description: an adapter's name (its JUDGE_CONTEXT) or free text",
    )
    p.add_argument("--mode", choices=["scout", "layer"], default="scout")
    p.add_argument("--model", help="judge model, e.g. anthropic/claude-sonnet-4-6")
    p.add_argument("--k-rolls", type=int, default=1, help="layer mode: rolls per turn")
    p.add_argument("--spec", help="layer mode: the Transect spec.yaml")
    p.add_argument("--scans", default="scans/judge", help="scan output folder")
    p.add_argument("--price-in", type=float, default=3.0, help="$ per M input tokens")
    p.add_argument("--price-out", type=float, default=15.0, help="$ per M output tokens")
    p.add_argument(
        "--yes-spend",
        action="store_true",
        help="actually call the judge model (costs money; get the OK first)",
    )
    p.set_defaults(func=main)
    return p


def main(args: argparse.Namespace) -> int:
    params = dict(args.param) or None
    r = get_rubric(args.rubric, params, args.context)
    est: Estimate = estimate(
        args.logs, len(r.prompt()), args.k_rolls, args.price_in, args.price_out
    )
    print("estimate:", est)
    if not args.model or not (args.yes_spend or is_free(args.model)):
        print("not running: pass --model and --yes-spend to run the judged scan")
        return 0
    where = run_judge(
        args.logs,
        args.rubric,
        args.model,
        yes_spend=args.yes_spend,
        mode=args.mode,
        params=params,
        context=args.context,
        scans_dir=args.scans,
        spec=args.spec,
        k_rolls=args.k_rolls,
    )
    print("scan:" if args.mode == "scout" else "report:", where)
    return 0
