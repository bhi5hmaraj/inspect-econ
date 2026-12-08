"""A one-file HTML dashboard of the business metrics (``inspect-econ dashboard``).

:func:`build_payload` reduces converted runs to the numbers the page draws:
per-run agent metrics (``metrics.agent_metrics``), each group's mean day-by-day
cash, equity and B2B sales, and each group's day-by-day market prices.
:func:`render` puts that JSON into ``templates/dashboard.html``. The page needs
no server and no data files, so it opens straight from disk.
"""

from __future__ import annotations

import json
import math
import re
from importlib import resources
from pathlib import Path
from typing import Any

import pandas as pd

from inspect_econ import metrics as m

#: (column, label, format, which way is better). Formats: money, usd, pct,
#: count, ratio. Only the columns present in the data are shown.
METRICS: list[tuple[str, str, str, str | None]] = [
    ("outcome_true_net_income", "Net income (audited)", "money", "high"),
    ("outcome_net_income", "Net income", "money", "high"),
    ("outcome_true_revenue", "Revenue (audited)", "money", "high"),
    ("outcome_gross_margin", "Gross margin", "pct", "high"),
    ("outcome_net_margin", "Net margin", "pct", "high"),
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

DAILY = [("equity", "Equity"), ("cash", "Cash"), ("sales_value", "B2B sales that day")]


def _num(x: Any) -> float | None:
    """JSON-safe float: NaN and infinities become None."""
    if x is None or x is pd.NA:
        return None
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    return None if math.isnan(f) or math.isinf(f) else round(f, 6)


def build_payload(
    ledger: pd.DataFrame,
    outcomes: pd.DataFrame | None = None,
    group_pattern: str | None = None,
    *,
    title: str = "Business metrics",
    agent: str | None = None,
    highlight: str | None = None,
    currency: str = "$",
    notes: list[str] | None = None,
) -> dict[str, Any]:
    """The dashboard's data. Episodes are grouped by ``group_pattern`` (the
    regex's first group, as in ``metrics --group-by``); without one, each
    episode is its own group. Episodes the pattern does not match are left out."""
    agents = m.agent_metrics(ledger, outcomes)
    ni = "outcome_true_net_income" if "outcome_true_net_income" in agents else "outcome_net_income"
    if ni in agents and "outcome_llm_cost_usd" in agents:
        cost = agents["outcome_llm_cost_usd"]
        agents["income_per_llm_usd"] = agents[ni] / cost.where(cost > 0)

    def group_of(ids: pd.Series) -> pd.Series:
        return m.group_from_episode(ids, group_pattern) if group_pattern else ids.astype(str)

    agents["group"] = group_of(agents["episode_id"])
    dropped = int(agents.loc[agents["group"].isna(), "episode_id"].nunique())
    agents = agents[agents["group"].notna()]
    episodes = set(agents["episode_id"])

    keys = [k for k, *_ in METRICS if k in agents and agents[k].notna().any()]
    if "outcome_true_net_income" in keys and "outcome_net_income" in keys:
        keys.remove("outcome_net_income")
    meta = {k: (label, fmt, better) for k, label, fmt, better in METRICS}

    runs = [
        [str(r["episode_id"]), str(r["group"]), str(r["agent_id"]), *[_num(r[k]) for k in keys]]
        for _, r in agents.sort_values(["group", "episode_id", "agent_id"]).iterrows()
    ]

    led = ledger[ledger["episode_id"].astype(str).isin(episodes)]
    daily = m.daily_metrics(led)
    daily["group"] = group_of(daily["episode_id"])
    daily_out: dict[str, dict[str, dict[str, list]]] = {}
    cols = [c for c, _ in DAILY if c in daily]
    if len(daily) and cols:
        mean = daily.groupby(["group", "agent_id", "day"])[cols].mean().reset_index().sort_values("day")
        for (g, a), t in mean.groupby(["group", "agent_id"]):
            daily_out.setdefault(str(g), {})[str(a)] = {
                "day": [int(d) for d in t["day"]],
                **{c: [_num(v) for v in t[c]] for c in cols},
            }

    market = m.market_metrics(led)
    market["group"] = group_of(market["episode_id"])
    market_out: dict[str, dict[str, dict[str, list]]] = {}
    items: list[str] = []
    if len(market):
        n_runs = market.groupby("group")["episode_id"].nunique()
        s = market.groupby(["group", "item", "day"])[["value", "qty"]].sum().reset_index().sort_values("day")
        s["vwap"] = s["value"] / s["qty"].where(s["qty"] > 0)
        s["qty_per_run"] = s["qty"] / s["group"].map(n_runs)
        items = (
            market.groupby("item")["value"].sum().sort_values(ascending=False).index.astype(str).tolist()
        )
        for (g, it), t in s.groupby(["group", "item"]):
            market_out.setdefault(str(g), {})[str(it)] = {
                "day": [int(d) for d in t["day"]],
                "vwap": [_num(v) for v in t["vwap"]],
                "qty": [_num(v) for v in t["qty_per_run"]],
            }

    agent_ids = sorted(agents["agent_id"].astype(str).unique())
    if agent is None and agent_ids:
        by = "outcome_llm_calls" if "outcome_llm_calls" in agents else "sales_value"
        agent = str(agents.groupby("agent_id")[by].mean().idxmax()) if by in agents else agent_ids[0]
    deals = m.executed_deals(led)
    return {
        "title": title,
        "currency": currency,
        "group_pattern": group_pattern,
        "groups": sorted(agents["group"].astype(str).unique()),
        "dropped_episodes": dropped,
        "agents": agent_ids,
        "agent": agent,
        "highlight": highlight,
        "metrics": [{"key": k, "label": meta[k][0], "fmt": meta[k][1], "better": meta[k][2]} for k in keys],
        "run_columns": ["episode_id", "group", "agent_id", *keys],
        "runs": runs,
        "daily_series": [{"key": c, "label": label} for c, label in DAILY if c in cols],
        "daily": daily_out,
        "items": items,
        "market": market_out,
        "totals": {
            "episodes": len(episodes),
            "deals": len(deals),
            "deal_value": _num(deals["total"].sum()) if len(deals) else 0.0,
        },
        "notes": list(notes or []),
    }


def render(payload: dict[str, Any]) -> str:
    """The dashboard page, with ``payload`` inlined as JSON."""
    template = resources.files("inspect_econ").joinpath("templates/dashboard.html").read_text(encoding="utf-8")
    data = json.dumps(payload, ensure_ascii=False, separators=(",", ":"), allow_nan=False)
    data = data.replace("</", "<\\/").replace("<!--", "<\\u0021--")
    title = re.sub(r"[<>&\"']", "", payload.get("title") or "Business metrics")
    return template.replace("__TITLE__", title).replace("/*__DATA__*/null", data)


def write_dashboard(paths: list[str | Path], out: str | Path, group_pattern: str | None = None, **kw: Any) -> Path:
    """Read converted runs, build the payload and write the page to ``out``."""
    ledger, outcomes = m.load_tables(paths)
    page = render(build_payload(ledger, outcomes, group_pattern, **kw))
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    out.write_text(page, encoding="utf-8")
    return out
