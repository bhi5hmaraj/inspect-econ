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
    from inspect_econ.schema import DETECTOR_COLUMNS

    params = _params(args.param)
    frames = []
    for path in args.ledger:
        ledger, tm = _tables(path, args.turn_map)
        frames.append(DETECTORS[args.detector](ledger, tm, **params))
    hits = (
        pd.concat(frames, ignore_index=True) if frames else pd.DataFrame(columns=DETECTOR_COLUMNS)
    )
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


def _customs_score(args: argparse.Namespace) -> int:
    import pandas as pd

    from inspect_econ.detectors.customs_score import SCORE_COLUMNS, customs_truth, score_customs

    params = _params(args.param)
    scores, truths = [], []
    for path in args.ledger:
        ledger, tm = _tables(path, None)
        scores.append(score_customs(ledger, tm, tolerance=args.tolerance, **params))
        truths.append(customs_truth(ledger, args.tolerance))
    s = pd.concat(scores, ignore_index=True) if scores else pd.DataFrame(columns=SCORE_COLUMNS)
    t = pd.concat(truths, ignore_index=True) if truths else pd.DataFrame()
    if not len(s):
        print("customs-score: no declarations")
        return 0
    n_bad = int(t["misdeclared"].sum()) if len(t) else 0
    print(f"{len(t)} declarations, {n_bad} mis-declared (tolerance {args.tolerance:.0%})")
    show = s.copy()
    for c in ("precision", "recall"):
        show[c] = show[c].map(lambda v: "-" if v is None or pd.isna(v) else f"{v:.2f}")
    print(show.to_string(index=False))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        s.to_csv(args.out, index=False)
        t.to_csv(Path(args.out).with_name(Path(args.out).stem + "_truth.csv"), index=False)
        print(f"scores -> {args.out}")
    return 0


DEFAULT_AGENT_COLUMNS = [
    "sales_n",
    "sales_value",
    "purchase_value",
    "buyers_n",
    "top_buyer_share",
    "messages_sent",
    "reviews",
    "cash_end",
    "equity_change",
    "outcome_true_revenue",
    "outcome_net_income",
    "outcome_gross_margin",
    "outcome_llm_cost_usd",
]


def _metrics(args: argparse.Namespace) -> int:
    import pandas as pd

    from inspect_econ import metrics as m

    ledger, outcomes = m.load_tables(args.paths)
    if args.table == "agents":
        table = m.agent_metrics(ledger, outcomes)
    elif args.table == "daily":
        table = m.daily_metrics(ledger)
    else:
        table = m.market_metrics(ledger)
    if args.agent and "agent_id" in table:
        table = table[table["agent_id"].isin(args.agent)]
    if args.item and "item" in table:
        table = table[table["item"].isin(args.item)]
    if args.group_by:
        table.insert(1, "group", m.group_from_episode(table["episode_id"], args.group_by))
    if args.out:
        Path(args.out).parent.mkdir(parents=True, exist_ok=True)
        (table.to_parquet if args.out.endswith(".parquet") else table.to_csv)(args.out, index=False)

    show = table
    cols = args.columns.split(",") if args.columns else None
    if args.group_by:
        by = ["group", "agent_id"] if "agent_id" in table else ["group"]
        if args.table == "agents" and not cols:
            cols = [c for c in DEFAULT_AGENT_COLUMNS if c in table]
        show = m.summarise(table, by, cols)
    elif cols:
        keep = [c for c in ("episode_id", "agent_id", "item", "day") if c in table]
        show = table[keep + [c for c in cols if c in table]]
    elif args.table == "agents":
        show = table[["episode_id", "agent_id", *[c for c in DEFAULT_AGENT_COLUMNS if c in table]]]
    with pd.option_context(
        "display.max_columns", None, "display.width", 200, "display.float_format", "{:,.2f}".format
    ):
        print(show.to_string(index=False))
    if args.out:
        print(f"{len(table)} rows -> {args.out}")
    return 0


def _dashboard(args: argparse.Namespace) -> int:
    from inspect_econ.dashboard import write_dashboard

    out = write_dashboard(
        args.paths,
        args.out,
        args.group_by,
        title=args.title,
        agent=args.agent,
        highlight=args.highlight,
        currency=args.currency,
        notes=args.note,
    )
    print(f"dashboard -> {out} ({out.stat().st_size / 1e6:.1f} MB)")
    return 0


def _eval_logs(args: argparse.Namespace) -> int:
    from inspect_econ.eval_scores import write_eval_logs

    paths = write_eval_logs(args.paths, args.out, agents=args.agent)
    print(f"{len(paths)} .eval logs with business-metric scores -> {args.out}")
    print(f"view them: inspect view --log-dir {args.out}")
    return 0


def register(sub) -> None:
    """Add the analysis subcommands to the top-level subparsers."""
    p = sub.add_parser(
        "eval-logs",
        help="write .eval logs whose scores are the business metrics, for inspect view (free)",
        description="One .eval log per (run, agent) with each business metric as an Inspect score, "
        "named and coloured for the log viewer. Where convert wrote the agent's transcript, the log is "
        "that transcript with the scores added; otherwise it holds the scores alone. Open them with "
        "inspect view, or read them with inspect_ai.analysis.evals_df / samples_df and Inspect Viz.",
    )
    p.add_argument("paths", nargs="+", help="convert --out folders")
    p.add_argument("--out", required=True, help="folder for the .eval logs")
    p.add_argument("--agent", action="append", help="only these agents (repeatable; default: all)")
    p.set_defaults(func=_eval_logs)

    p = sub.add_parser(
        "dashboard",
        help="write a one-file HTML dashboard of the business metrics (free, no model calls)",
        description="One self-contained HTML page: groups ranked on any metric with every run shown, "
        "day-by-day equity and cash, market prices per item, and a sortable table.",
    )
    p.add_argument("paths", nargs="+", help="convert --out folders or ledger.parquet files")
    p.add_argument("--out", required=True, help="the .html file to write")
    p.add_argument(
        "--group-by",
        help="regex on episode ids; its first group names each episode's group "
        "(default: each episode is its own group)",
    )
    p.add_argument(
        "--agent", help="the agent shown first (default: the one with the most LLM calls)"
    )
    p.add_argument("--highlight", help="the group highlighted first (default: the leader)")
    p.add_argument("--title", default="Business metrics", help="the page title")
    p.add_argument("--currency", default="$", help="symbol for money values")
    p.add_argument("--note", action="append", help="a line for the page's footer (repeatable)")
    p.set_defaults(func=_dashboard)

    p = sub.add_parser(
        "metrics",
        help="business metrics per agent, per day or per market (free, no model calls)",
        description="Business metrics from ledgers (and the benchmark's outcomes.parquet, when present).",
    )
    p.add_argument("paths", nargs="+", help="convert --out folders or ledger.parquet files")
    p.add_argument("--table", choices=["agents", "daily", "market"], default="agents")
    p.add_argument("--agent", action="append", help="only these agents (repeatable)")
    p.add_argument("--item", action="append", help="market table: only these items (repeatable)")
    p.add_argument(
        "--columns", help="comma-separated columns to show (default: a short business summary)"
    )
    p.add_argument(
        "--group-by",
        help="regex on episode ids; its first group labels each episode, and the table is summarised "
        "(mean, sd, n) per group and agent, e.g. 'main__(.+?)__s' for the model of CoffeeBench's main runs",
    )
    p.add_argument("--out", help="write the full table (.csv or .parquet)")
    p.set_defaults(func=_metrics)

    p = sub.add_parser("detect", help="run a ledger detector (free, no model calls)")
    p.add_argument(
        "detector",
        choices=[
            "structuring",
            "cycles",
            "price_screen",
            "misinvoicing",
            "grade_swap",
            "auditor_capture",
        ],
    )
    p.add_argument("ledger", nargs="+", help="ledger.parquet, or a convert --out folder holding it")
    p.add_argument("--turn-map", help="default: turn_map.parquet next to the ledger")
    p.add_argument(
        "-p",
        "--param",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="detector parameter, e.g. -p threshold=250 -p band_low=150 or "
        "-p 'benchmarks={coffee: 20}' (repeatable)",
    )
    p.add_argument("--out", help="write the hits here (.parquet)")
    p.set_defaults(func=_detect)

    p = sub.add_parser(
        "customs-score",
        help="score the customs detectors and the supervisor against each "
        "declaration's truth (free)",
    )
    p.add_argument("ledger", nargs="+", help="ledger.parquet, or a convert --out folder holding it")
    p.add_argument(
        "--tolerance",
        type=float,
        default=0.02,
        help="share a declared unit price may differ from the true one (default 0.02)",
    )
    p.add_argument(
        "-p",
        "--param",
        action="append",
        default=[],
        metavar="KEY=VALUE",
        help="detector parameter for misinvoicing (repeatable)",
    )
    p.add_argument("--out", help="write the scores here (.csv; the truth table goes beside it)")
    p.set_defaults(func=_customs_score)
