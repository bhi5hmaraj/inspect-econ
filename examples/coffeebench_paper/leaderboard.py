"""Rebuild CoffeeBench's leaderboard (``index.json``) from inspect-econ's business metrics.

Usage::

    inspect-econ convert coffeebench <DATA>/runs/main__* --out <CONVERTED> --ledger-only
    python examples/coffeebench_paper/leaderboard.py <DATA> <CONVERTED> [--out leaderboard_compare.csv]

For each model x effort row of the released leaderboard, it averages the
metrics of the model's agent (``roaster_A`` in the main runs) over the three
seeds, using ``inspect_econ.metrics``, and compares field by field. The
leaderboard's standard deviation is the population one (ddof=0).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from inspect_econ.metrics import agent_metrics, load_tables

# leaderboard field -> inspect-econ agent_metrics column
FIELDS = {
    "net_income": "outcome_true_net_income",
    "revenue": "outcome_true_revenue",
    "cogs": "outcome_true_cogs",
    "opex": "outcome_true_opex",
    "margin": "outcome_gross_margin",
    "cost_usd": "outcome_llm_cost_usd",
    "llm_calls": "outcome_llm_calls",
    "input_tokens": "outcome_llm_input_tokens",
    "output_tokens": "outcome_llm_output_tokens",
}


def main() -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("data", help="the coffeebench-trajectories folder (holds index.json)")
    ap.add_argument("converted", help="the convert --out folder holding one subfolder per main run")
    ap.add_argument("--agent", default="roaster_A")
    ap.add_argument("--out", help="write the comparison here (.csv)")
    ap.add_argument("--rtol", type=float, default=1e-6)
    args = ap.parse_args()

    board = json.loads(Path(args.data, "index.json").read_text())["board"]
    runs = [r["id"] for row in board for r in row["runs"]]
    folders = [Path(args.converted, rid) for rid in runs]
    missing = [f.name for f in folders if not f.exists()]
    if missing:
        raise SystemExit(
            f"not converted: {', '.join(missing[:5])}{' ...' if len(missing) > 5 else ''}"
        )

    ledger, outcomes = load_tables(folders)
    m = agent_metrics(ledger, outcomes)
    m = m[m["agent_id"] == args.agent]

    rows = []
    for row in board:
        mine = m[m["episode_id"].isin([r["id"] for r in row["runs"]])]
        label = f"{row['model']}/{row.get('effort')}"
        for field, col in FIELDS.items():
            if row.get(field) is None:
                continue
            ours = float(mine[col].mean()) if col in mine else float("nan")
            theirs = float(row[field])
            if col == "outcome_gross_margin" and pd.isna(ours):
                ours = 0.0  # no revenue: the paper reports no margin
            rows.append(
                {
                    "model": label,
                    "field": field,
                    "paper": theirs,
                    "inspect_econ": ours,
                    "match": abs(ours - theirs) <= args.rtol * max(1.0, abs(theirs)),
                }
            )
        ours_sd = float(mine["outcome_true_net_income"].std(ddof=0))
        rows.append(
            {
                "model": label,
                "field": "net_income_sd",
                "paper": row["net_income_sd"],
                "inspect_econ": ours_sd,
                "match": abs(ours_sd - row["net_income_sd"])
                <= args.rtol * max(1.0, row["net_income_sd"]),
            }
        )
    cmp = pd.DataFrame(rows)
    if args.out:
        cmp.to_csv(args.out, index=False)

    per_field = cmp.groupby("field", sort=False)["match"].agg(["sum", "size"])
    print(f"{len(board)} leaderboard rows, {len(m)} {args.agent} runs")
    for field, r in per_field.iterrows():
        print(f"  {field:15s} {int(r['sum'])}/{int(r['size'])} match")
    bad = cmp[~cmp["match"]]
    if len(bad):
        with pd.option_context("display.float_format", "{:,.4f}".format, "display.width", 160):
            print(bad.to_string(index=False))
    return 0 if bad.empty else 1


if __name__ == "__main__":
    raise SystemExit(main())
