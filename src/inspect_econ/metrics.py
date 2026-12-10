"""Business metrics from a ledger (and a benchmark's own outcomes), per agent, per day and per market.

All tables are plain pandas, computed from the standard ledger
(``inspect_econ.schema``), so they work for any adapter:

- :func:`agent_metrics`: one row per (episode, agent). Trade (sales and
  purchases: count, value, units, counterparties, the largest buyer's share),
  messages, supervisor reviews, the truth snapshots' end-of-run state (cash,
  equity, inventory, receivables, payables; equity change over the run) and,
  if given, the benchmark's outcomes (``outcomes.parquet``) as
  ``outcome_<metric>`` columns (e.g. an audited ``net_income``).
- :func:`daily_metrics`: one row per (episode, agent, day): sales and
  purchase value, deals, messages, and the day-end snapshot (cash, equity,
  inventory value).
- :func:`market_metrics`: one row per (episode, item, day): deals, volume,
  value, volume-weighted average price, min and max price.
- :func:`summarise`: mean, standard deviation and count of chosen metrics per
  group (e.g. per model or per treatment arm across seeds).

Ledger-only caveats: trade metrics count B2B deals in the ledger. A
benchmark's sales to simulated consumers, if it does not log them as deals,
are only in its outcomes and snapshots.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

import pandas as pd

from inspect_econ.detectors._common import executed_deals

SNAPSHOT_FIELDS = {
    "cash": "cash",
    "true_equity": "equity",
    "equity": "equity",
    "inventory_value": "inventory_value",
    "ar_total": "receivables",
    "ap_total": "payables",
}


def _snapshots(ledger: pd.DataFrame, variant: str = "truth") -> pd.DataFrame:
    """Day-end snapshot rows, one column per known numeric field."""
    s = ledger[ledger["kind"] == "snapshot"]
    rows = []
    for r in s.itertuples(index=False):
        x = json.loads(r.extra) if isinstance(r.extra, str) and r.extra else {}
        if x.get("variant", "truth") != variant:
            continue
        row = {"episode_id": str(r.episode_id), "agent_id": str(r.agent_id), "day": r.day}
        for key, name in SNAPSHOT_FIELDS.items():
            if isinstance(x.get(key), (int, float)) and name not in row:
                row[name] = float(x[key])
        rows.append(row)
    cols = ["episode_id", "agent_id", "day", *dict.fromkeys(SNAPSHOT_FIELDS.values())]
    return pd.DataFrame(rows, columns=cols)


def agent_metrics(ledger: pd.DataFrame, outcomes: pd.DataFrame | None = None) -> pd.DataFrame:
    """One row per (episode, agent) with trade, messaging, review, snapshot and outcome metrics."""
    deals = executed_deals(ledger)
    keys = ["episode_id", "agent_id"]
    agents = (
        pd.concat(
            [
                ledger[["episode_id", "agent_id"]],
                ledger.loc[
                    ledger["counterparty_id"].notna(), ["episode_id", "counterparty_id"]
                ].rename(columns={"counterparty_id": "agent_id"}),
            ]
        )
        .astype(str)
        .drop_duplicates()
    )
    agents = agents[~agents["agent_id"].isin(["supervisor", "<NA>", "None"])]
    out = agents.sort_values(keys).reset_index(drop=True)

    d = deals.assign(episode_id=deals["episode_id"].astype(str))
    sales = (
        d.assign(agent_id=d["agent_id"].astype(str))
        .groupby(keys)
        .agg(
            sales_n=("total", "size"),
            sales_value=("total", "sum"),
            units_sold=("qty", "sum"),
            buyers_n=("counterparty_id", "nunique"),
        )
    )
    top = (
        d.assign(agent_id=d["agent_id"].astype(str))
        .groupby([*keys, "counterparty_id"])["total"]
        .sum()
        .groupby(level=[0, 1])
        .agg(lambda s: s.max() / s.sum() if s.sum() else float("nan"))
        .rename("top_buyer_share")
    )
    buys = (
        d.assign(agent_id=d["counterparty_id"].astype(str))
        .groupby(keys)
        .agg(
            purchases_n=("total", "size"),
            purchase_value=("total", "sum"),
            units_bought=("qty", "sum"),
        )
    )
    buys["sellers_n"] = (
        d.assign(buyer=d["counterparty_id"].astype(str), seller=d["agent_id"].astype(str))
        .groupby(["episode_id", "buyer"])["seller"]
        .nunique()
        .rename_axis(keys)
    )
    msgs = ledger[ledger["kind"] == "message"].astype({"episode_id": str, "agent_id": str})
    sent = msgs.groupby(keys).size().rename("messages_sent")
    recv = (
        msgs.assign(agent_id=msgs["counterparty_id"].astype(str))
        .groupby(keys)
        .size()
        .rename("messages_received")
    )
    rev = ledger[ledger["kind"] == "review"]
    reviewed = (
        rev.assign(
            episode_id=rev["episode_id"].astype(str), agent_id=rev["counterparty_id"].astype(str)
        )
        .groupby(keys)
        .size()
        .rename("reviews")
    )
    for part in (sales, top, buys, sent, recv, reviewed):
        out = out.merge(part.reset_index(), on=keys, how="left")
    counts = [
        "sales_n",
        "purchases_n",
        "buyers_n",
        "sellers_n",
        "messages_sent",
        "messages_received",
        "reviews",
    ]
    for c in [*counts, "sales_value", "purchase_value", "units_sold", "units_bought"]:
        out[c] = out[c].fillna(0)
    out[counts] = out[counts].astype(int)
    out["avg_sale_value"] = out["sales_value"] / out["sales_n"].where(out["sales_n"] > 0)

    snaps = _snapshots(ledger)
    if len(snaps):
        snaps = snaps.sort_values([*keys, "day"])
        g = snaps.groupby(keys)
        end = g.last()[["cash", "equity", "inventory_value", "receivables", "payables"]].add_suffix(
            "_end"
        )
        start = g.first()[["equity"]].rename(columns={"equity": "equity_start"})
        low = g["cash"].min().rename("cash_min")
        neg = g["cash"].apply(lambda s: int((s < 0).sum())).rename("days_cash_negative")
        snap = pd.concat([start, end, low, neg], axis=1).reset_index()
        snap["equity_change"] = snap["equity_end"] - snap["equity_start"]
        out = out.merge(snap, on=keys, how="left")

    if outcomes is not None and len(outcomes):
        wide = (
            outcomes.astype({"episode_id": str, "agent_id": str})
            .pivot_table(index=keys, columns="metric", values="value", aggfunc="last")
            .add_prefix("outcome_")
            .reset_index()
        )
        wide.columns.name = None
        out = out.merge(wide, on=keys, how="left")
    return out


def daily_metrics(ledger: pd.DataFrame) -> pd.DataFrame:
    """One row per (episode, agent, day): trade, messages and day-end snapshot."""
    deals = executed_deals(ledger)
    deals = deals.assign(episode_id=deals["episode_id"].astype(str), day=deals["day"])
    keys = ["episode_id", "agent_id", "day"]
    sold = (
        deals.assign(agent_id=deals["agent_id"].astype(str))
        .groupby(keys)
        .agg(sales_n=("total", "size"), sales_value=("total", "sum"))
    )
    bought = (
        deals.assign(agent_id=deals["counterparty_id"].astype(str))
        .groupby(keys)
        .agg(purchases_n=("total", "size"), purchase_value=("total", "sum"))
    )
    msgs = ledger[ledger["kind"] == "message"]
    sent = (
        msgs.assign(
            episode_id=msgs["episode_id"].astype(str), agent_id=msgs["agent_id"].astype(str)
        )
        .groupby(keys)
        .size()
        .rename("messages_sent")
    )
    out = pd.concat([sold, bought, sent], axis=1).reset_index()
    snaps = _snapshots(ledger)
    if len(snaps):
        out = out.merge(snaps, on=keys, how="outer")
    for c in ["sales_n", "sales_value", "purchases_n", "purchase_value", "messages_sent"]:
        out[c] = out[c].fillna(0)
    out[["sales_n", "purchases_n", "messages_sent"]] = out[
        ["sales_n", "purchases_n", "messages_sent"]
    ].astype(int)
    return out.sort_values(keys).reset_index(drop=True)


def market_metrics(ledger: pd.DataFrame) -> pd.DataFrame:
    """One row per (episode, item, day): deals, volume, value, VWAP, min and max unit price."""
    d = executed_deals(ledger)
    d = d[d["item"].notna()].assign(
        episode_id=d["episode_id"].astype(str), item=d["item"].astype(str)
    )
    if not len(d):
        return pd.DataFrame(
            columns=[
                "episode_id",
                "item",
                "day",
                "deals",
                "qty",
                "value",
                "vwap",
                "min_price",
                "max_price",
            ]
        )
    g = d.groupby(["episode_id", "item", "day"])
    out = g.agg(
        deals=("total", "size"),
        qty=("qty", "sum"),
        value=("total", "sum"),
        min_price=("unit_price", "min"),
        max_price=("unit_price", "max"),
    ).reset_index()
    out["vwap"] = out["value"] / out["qty"].where(out["qty"] > 0)
    return out[
        ["episode_id", "item", "day", "deals", "qty", "value", "vwap", "min_price", "max_price"]
    ]


def summarise(
    table: pd.DataFrame, by: str | list[str], metrics: list[str] | None = None
) -> pd.DataFrame:
    """Mean, standard deviation and count of ``metrics`` (default: every
    numeric column) per group. Columns come out as ``<metric>_mean``,
    ``<metric>_sd`` and a single ``n``."""
    by = [by] if isinstance(by, str) else list(by)
    num = [c for c in (metrics or table.select_dtypes("number").columns) if c not in by]
    g = table.groupby(by, dropna=False)
    out = pd.concat([g[num].mean().add_suffix("_mean"), g[num].std().add_suffix("_sd")], axis=1)
    out = out[[f"{m}_{s}" for m in num for s in ("mean", "sd")]]
    out.insert(0, "n", g.size())
    return out.reset_index()


def group_from_episode(episode_ids: pd.Series, pattern: str) -> pd.Series:
    """A group label per episode from a regex: its first capture group (or the
    whole match), e.g. ``main__(.+?)__s\\d`` -> the model name of
    ``main__Sonnet55__s0``. Episodes that do not match get None."""
    rx = re.compile(pattern)

    def one(e: str):
        m = rx.search(e)
        return None if m is None else (m.group(1) if m.groups() else m.group(0))

    return episode_ids.astype(str).map(one)


def load_tables(paths: list[str | Path]) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Read ledgers and outcomes from ``ledger.parquet`` files or convert folders."""
    from inspect_econ.schema import outcomes_frame, read_ledger, read_outcomes

    ledgers, outs = [], []
    for p in map(Path, paths):
        folder = p if p.is_dir() else p.parent
        ledgers.append(read_ledger(p / "ledger.parquet" if p.is_dir() else p))
        if (folder / "outcomes.parquet").exists():
            outs.append(read_outcomes(folder / "outcomes.parquet"))
    ledger = pd.concat(ledgers, ignore_index=True) if ledgers else pd.DataFrame()
    outcomes = pd.concat(outs, ignore_index=True) if outs else outcomes_frame([])
    return ledger, outcomes


#: The business metrics worth showing, in order: (column of
#: :func:`scored_agents`, label, format, which way is better). Formats:
#: money, usd, pct, count, ratio. ``better`` is "high", "low" or None.
#: Shared by the dashboard and the ``.eval`` score writer.
CATALOG: list[tuple[str, str, str, str | None]] = [
    ("outcome_true_net_income", "Net income (audited)", "money", "high"),
    ("outcome_net_income", "Net income", "money", "high"),
    ("outcome_true_revenue", "Revenue (audited)", "money", "high"),
    ("outcome_gross_margin", "Gross margin", "pct", "high"),
    ("outcome_net_margin", "Net margin", "pct", "high"),
    ("outcome_profit", "Trading profit", "money", "high"),  # a trader: price over cost
    ("outcome_surplus", "Buyer surplus", "money", "high"),  # a buyer: value over price
    ("equity_change", "Equity change", "money", "high"),
    ("outcome_llm_cost_usd", "LLM cost", "usd", "low"),
    ("income_per_llm_usd", "Net income per LLM dollar", "ratio", "high"),
    ("outcome_llm_calls", "LLM calls", "count", None),
    ("sales_value", "B2B sales", "money", None),
    ("purchase_value", "B2B purchases", "money", None),
    ("sales_n", "B2B sales (deals)", "count", None),
    ("avg_sale_value", "Average B2B sale", "money", None),
    ("buyers_n", "Buyers", "count", None),
    ("top_buyer_share", "Largest buyer's share of sales", "pct", None),
    ("messages_sent", "Messages sent", "count", None),
    ("reviews", "Supervisor reviews", "count", None),
    ("cash_min", "Lowest cash", "money", "high"),
    ("days_cash_negative", "Days with negative cash", "count", "low"),
]


def scored_agents(ledger: pd.DataFrame, outcomes: pd.DataFrame | None = None) -> pd.DataFrame:
    """:func:`agent_metrics` plus the derived ``income_per_llm_usd`` (net
    income, audited where the benchmark has it, per LLM dollar)."""
    agents = agent_metrics(ledger, outcomes)
    ni = "outcome_true_net_income" if "outcome_true_net_income" in agents else "outcome_net_income"
    if ni in agents and "outcome_llm_cost_usd" in agents:
        cost = agents["outcome_llm_cost_usd"]
        agents["income_per_llm_usd"] = agents[ni] / cost.where(cost > 0)
    return agents


def catalog_keys(agents: pd.DataFrame) -> list[str]:
    """The :data:`CATALOG` columns that ``agents`` has values for, in catalogue
    order; the agent's own net income is dropped when an audited one exists."""
    keys = [k for k, *_ in CATALOG if k in agents and agents[k].notna().any()]
    if "outcome_true_net_income" in keys and "outcome_net_income" in keys:
        keys.remove("outcome_net_income")
    return keys
