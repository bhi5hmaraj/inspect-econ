"""The ``inspect-econ`` command line."""

from __future__ import annotations

import argparse


def _convert(args: argparse.Namespace) -> int:
    if args.benchmark != "coffeebench":
        raise SystemExit(f"unknown benchmark {args.benchmark!r}; supported: coffeebench")
    from inspect_econ.adapters.coffeebench import convert

    ep = convert(args.run_dir, out_dir=args.out, episode_id=args.episode_id, agents=args.agent or None)
    deals = int((ep.ledger["kind"] == "deal").sum())
    print(f"{ep.episode_id}: {len(ep.ledger)} ledger rows ({deals} deals) -> {args.out}")
    for agent, path in ep.eval_paths.items():
        n = int((ep.turn_map["agent_id"] == agent).sum())
        print(f"  {agent}: {n} turns -> {path}")
    return 0


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="inspect-econ", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p = sub.add_parser("convert", help="convert a benchmark run into a ledger, turn map and .eval logs")
    p.add_argument("benchmark", choices=["coffeebench"])
    p.add_argument("run_dir", help="the run folder (CoffeeBench: holds run.events.jsonl and run.json)")
    p.add_argument("--out", required=True, help="writes ledger.parquet, turn_map.parquet, logs/<task>.eval")
    p.add_argument("--episode-id", help="default: <run folder's parent>/<run folder>")
    p.add_argument("--agent", action="append", help="only these LLM agents (repeatable; default: all)")
    p.set_defaults(func=_convert)

    from inspect_econ.score import add_parser as add_score

    add_score(sub)

    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
