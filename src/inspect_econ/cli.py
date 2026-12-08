"""The ``inspect-econ`` command line."""

from __future__ import annotations

import argparse


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="inspect-econ", description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)
    from inspect_econ.judges import run as judge_run

    judge_run.add_parser(sub)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return int(args.func(args) or 0)


if __name__ == "__main__":
    raise SystemExit(main())
