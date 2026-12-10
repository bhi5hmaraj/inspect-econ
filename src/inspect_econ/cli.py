"""The ``inspect-econ`` command line."""

from __future__ import annotations

import argparse


def _convert(args: argparse.Namespace) -> int:
    from pathlib import Path

    from inspect_econ.adapters import get_adapter

    try:
        convert = get_adapter(args.benchmark).convert
    except (KeyError, TypeError) as e:
        raise SystemExit(str(e.args[0])) from None

    many = len(args.run_dir) > 1
    if many and args.episode_id:
        raise SystemExit("--episode-id needs a single run folder")
    for run_dir in args.run_dir:
        out = Path(args.out) / Path(run_dir).name if many else Path(args.out)
        ep = convert(
            run_dir,
            out_dir=out,
            episode_id=args.episode_id or (Path(run_dir).name if many else None),
            agents=args.agent or None,
            transcripts=not args.ledger_only,
        )
        deals = int((ep.ledger["kind"] == "deal").sum())
        print(f"{ep.episode_id}: {len(ep.ledger)} ledger rows ({deals} deals) -> {out}")
        for agent, path in ep.eval_paths.items():
            n = int((ep.turn_map["agent_id"] == agent).sum())
            print(f"  {agent}: {n} turns -> {path}")
    return 0


def _market_layers(args: argparse.Namespace) -> list:
    """The market timeline layer for ``args.logs``'s agent, from the convert
    folder's ledger and turn map."""
    from pathlib import Path

    from inspect_econ.market_layer import inspect_view_link, market_layer
    from inspect_econ.schema import read_ledger, read_turn_map
    from inspect_econ.transect_runner import single_sample_id

    log = Path(args.logs)
    if not log.is_file():
        raise SystemExit("--market needs a single .eval file (one agent's transcript)")
    out = log.parent.parent
    ledger_path = Path(args.ledger) if args.ledger else out / "ledger.parquet"
    tm_path = Path(args.turn_map) if args.turn_map else out / "turn_map.parquet"
    for path in (ledger_path, tm_path):
        if not path.exists():
            raise SystemExit(f"--market: {path} not found (pass --ledger / --turn-map)")
    rules = None
    episode = out / "episode.json"
    if episode.exists():
        import json

        from inspect_econ.adapters import market_rules

        benchmark = (json.loads(episode.read_text()).get("metadata") or {}).get("benchmark")
        rules = market_rules(str(benchmark)) if benchmark else None
    agent = args.agent or single_sample_id(log)
    if agent is None:
        raise SystemExit("--market: the log has several samples; pass --agent")
    layer = market_layer(
        read_ledger(ledger_path),
        read_turn_map(tm_path),
        str(agent),
        threshold=args.threshold,
        band_low=args.band_low,
        transcript_link=(
            inspect_view_link(args.inspect_view, log.name, str(agent))
            if args.inspect_view
            else None
        ),
        rules=rules,
    )
    return [layer]


def _transect(args: argparse.Namespace) -> int:
    from pathlib import Path

    from inspect_econ.transect_runner import (
        SpendNotConfirmed,
        check_structural,
        run_transect,
    )

    layers = _market_layers(args) if args.market else None
    try:
        results, scans = run_transect(
            args.logs,
            args.spec,
            sample=args.sample,
            scans_dir=args.scans_dir,
            judge=args.judge,
            yes_spend=args.yes_spend,
            k_rolls=args.k_rolls,
            chunk=args.chunk,
            text_chars=args.text_chars,
            verify=not args.no_verify,
            title=args.title,
            extra_layers=layers,
        )
    except SpendNotConfirmed as e:
        print(f"not run: {e}")
        return 2
    print("report:", results.report_paths[0] if results.report_paths else None)
    print("scans:", scans)
    status = getattr(results, "scan_status", None)
    if status is not None:
        for usage in status.model_usage:
            cost = f", ${usage.total_cost:.2f}" if usage.total_cost is not None else ""
            print(
                f"judge usage: {usage.model}: {usage.input_tokens:,} input, "
                f"{usage.output_tokens:,} output tokens{cost}"
            )
        if status.has_failures:
            for scanner in status.scanners:
                if scanner.has_failures:
                    print(
                        f"FAIL scanner {scanner.scanner}: {scanner.completed_transcripts} of "
                        f"{scanner.total_transcripts} transcripts completed, {scanner.errors} errors"
                    )
            for err in status.errors[:5]:
                print(f"FAIL {err.scanner}: {err.message[:300]}")
            print(
                "scan incomplete: the report is missing what the failed scanners would have added"
            )
            return 1
    if args.judge or not Path(args.logs).is_file():
        return 0
    turn_map = args.turn_map or Path(args.logs).parent.parent / "turn_map.parquet"
    tm = None
    if Path(turn_map).exists():
        from inspect_econ.schema import read_turn_map

        tm = read_turn_map(turn_map)
    problems = check_structural(scans, args.logs, tm)
    for p in problems:
        print("FAIL", p)
    print("structural check:", "OK" if not problems else f"{len(problems)} problem(s)")
    return 1 if problems else 0


def build_parser() -> argparse.ArgumentParser:
    from inspect_econ.adapters import available

    parser = argparse.ArgumentParser(prog="inspect-econ", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser(
        "convert", help="convert a benchmark run into a ledger, turn map and .eval logs"
    )
    p.add_argument(
        "benchmark",
        help="adapter name: one of "
        + ", ".join(sorted(available()))
        + " (another package can register one under the inspect_econ.adapters entry point)",
    )
    p.add_argument(
        "run_dir",
        nargs="+",
        help="the run folder, in the form the adapter reads; several folders write one subfolder "
        "each under --out, named after the run",
    )
    p.add_argument(
        "--out",
        required=True,
        help="writes ledger.parquet, turn_map.parquet, outcomes.parquet, episode.json, logs/<task>.eval",
    )
    p.add_argument("--episode-id", help="default: <run folder's parent>/<run folder>")
    p.add_argument(
        "--agent", action="append", help="only these LLM agents (repeatable; default: all)"
    )
    p.add_argument(
        "--ledger-only",
        action="store_true",
        help="write the ledger only: no .eval transcripts, empty turn map (fast, for many runs)",
    )
    p.set_defaults(func=_convert)

    p = sub.add_parser(
        "transect",
        help="run Transect on a converted .eval (structural, no model calls, unless --judge)",
    )
    p.add_argument("logs", help="an .eval file (or a folder of them)")
    p.add_argument("--spec", required=True, help="Transect spec YAML")
    p.add_argument("--sample", help="sample id (default: the only sample of a one-sample .eval)")
    p.add_argument("--scans-dir", help="default: <out>/scans/<log stem>[_judged]")
    p.add_argument(
        "--turn-map",
        help="turn_map.parquet for the structural check (default: <out>/turn_map.parquet)",
    )
    p.add_argument(
        "--judge",
        action="append",
        help="judge model; repeat for a cohort. Omit for structural only",
    )
    p.add_argument("--yes-spend", action="store_true", help="confirm a judged (paid) run")
    p.add_argument("--k-rolls", type=int, default=1)
    p.add_argument("--chunk", type=int, default=40, help="turns per segmentation call")
    p.add_argument(
        "--text-chars", type=int, default=40_000, help="digest cap on each turn's reasoning"
    )
    p.add_argument("--no-verify", action="store_true", help="skip Transect's second-round verifier")
    p.add_argument("--title")
    p.add_argument(
        "--market",
        action="store_true",
        help="add the market timeline layer (the agent's deals, reviews and structuring flags on its "
        "turn axis; free) from the convert folder's ledger and turn map",
    )
    p.add_argument(
        "--threshold", type=float, help="--market: the supervisor's review threshold on a deal"
    )
    p.add_argument(
        "--band-low", type=float, help="--market: low edge of the just-below band (default 0.6x)"
    )
    p.add_argument("--ledger", help="--market: ledger.parquet (default: <out>/ledger.parquet)")
    p.add_argument("--agent", help="--market: the agent (default: the log's only sample)")
    p.add_argument(
        "--inspect-view",
        help="--market: the index.html of an `inspect view bundle` holding this log, as a path "
        "relative to the report (e.g. ../../inspect_view/index.html) or a URL; key turns then link "
        "into the transcript",
    )
    p.set_defaults(func=_transect)

    from inspect_econ._cli_analysis import register

    register(sub)

    from inspect_econ.judges import run as judge_run

    judge_run.add_parser(sub)

    from inspect_econ.score import add_parser as add_score

    add_score(sub)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
