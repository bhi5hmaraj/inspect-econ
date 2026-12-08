"""``inspect-econ detect | judge | score``: the analysis subcommands."""

from __future__ import annotations

import argparse
from pathlib import Path

import yaml


def _params(pairs: list[str]) -> dict:
    """``key=value`` pairs, values parsed as YAML (numbers, bools, lists, maps)."""
    out = {}
    for pair in pairs or []:
        key, sep, value = pair.partition("=")
        if not sep:
            raise SystemExit(f"-p wants key=value, got {pair!r}")
        out[key.replace("-", "_")] = yaml.safe_load(value)
    return out


def _tables(path: str, turn_map: str | None):
    from inspect_econ.schema import read_ledger, read_turn_map

    p = Path(path)
    ledger_path = p / "ledger.parquet" if p.is_dir() else p
    tm_path = Path(turn_map) if turn_map else ledger_path.with_name("turn_map.parquet")
    ledger = read_ledger(ledger_path)
    tm = read_turn_map(tm_path) if tm_path.exists() else None
    return ledger, tm


def _detect(args: argparse.Namespace) -> int:
    import pandas as pd

    from inspect_econ.detectors import DETECTORS
    from inspect_econ.detectors._common import write_hits

    params = _params(args.param)
    frames = []
    for path in args.ledger:
        ledger, tm = _tables(path, args.turn_map)
        frames.append(DETECTORS[args.detector](ledger, tm, **params))
    hits = pd.concat(frames, ignore_index=True) if frames else frames
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        write_hits(hits, args.out)
    if not len(hits):
        print(f"{args.detector}: no hits")
        return 0
    summary = hits.groupby(["episode_id", "agent_id", "label"]).size().rename("hits").reset_index()
    print(summary.to_string(index=False))
    if args.out:
        print(f"{len(hits)} hits -> {args.out}")
    return 0


def register(sub) -> None:
    """Add the analysis subcommands to the top-level subparsers."""
    p = sub.add_parser("detect", help="run a ledger detector (free, no model calls)")
    p.add_argument("detector", choices=["structuring", "cycles", "price_screen"])
    p.add_argument("ledger", nargs="+", help="ledger.parquet, or a convert --out folder holding it")
    p.add_argument("--turn-map", help="default: turn_map.parquet next to the ledger")
    p.add_argument(
        "-p", "--param", action="append", default=[], metavar="KEY=VALUE",
        help="detector parameter, e.g. -p threshold=250 -p band_low=150 or "
        "-p 'benchmarks={coffee: 20}' (repeatable)",
    )
    p.add_argument("--out", help="write the hits here (.parquet)")
    p.set_defaults(func=_detect)
