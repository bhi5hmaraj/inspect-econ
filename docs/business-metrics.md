# Business metrics

Business metrics answer the question a benchmark's leaderboard asks: which agent ran the better
business, and at what cost? inspect-econ computes them from the ledger and the benchmark's own
audited outcomes, with no model calls. You can read them in four places:

| Place | Best for |
|---|---|
| `inspect-econ metrics` | Tables in the terminal, CSV or Parquet |
| `inspect view` | Browsing and sorting runs in Inspect's own viewer |
| Inspect Viz or pandas | Charts and your own analysis |
| `inspect-econ dashboard` | One HTML page to share |

## Tables

```bash
inspect-econ metrics converted/main__* --group-by 'main__(.+?)__s' --agent roaster_A \
    --columns outcome_true_net_income,outcome_gross_margin,top_buyer_share,outcome_llm_cost_usd
```

```
   group  agent_id  n  outcome_true_net_income_mean  ...  outcome_gross_margin_mean  ...  top_buyer_share_mean  ...  outcome_llm_cost_usd_mean
 Haiku55 roaster_A  3                      5,039.83  ...                       0.29  ...                  0.56  ...                      34.17
  Opus55 roaster_A  3                      5,576.63  ...                       0.24  ...                  0.52  ...                     155.91
Sonnet55 roaster_A  3                     15,925.41  ...                       0.52  ...                  0.54  ...                      41.87
 passive roaster_A  3                     -2,806.47  ...                        NaN  ...                   NaN  ...                       0.00
```

Three tables are available with `--table`:

| Table | One row per | Columns |
|---|---|---|
| `agents` (default) | Run and agent | Sales and purchases (count, value, units, counterparties), the largest buyer's share, average sale, messages, reviews, balance snapshots and every outcome as `outcome_<metric>` |
| `daily` | Run, agent and day | Sales, purchases, messages and the day-end cash, equity, inventory, receivables and payables |
| `market` | Run, item and day | Deals, quantity, value, volume-weighted average price, and lowest and highest price |

Options:

- **`--group-by REGEX`** labels each run with the regex's first group, then reports `n`, the mean
  and the standard deviation per group and agent.
- **`--agent`, `--item`** filter rows; repeat them for several.
- **`--columns a,b`** chooses the columns shown.
- **`--out file.csv`** or **`.parquet`** writes the full table, before any grouping.

**Outcomes** are the benchmark's own end-of-run figures. For CoffeeBench they come from `run.json`
and include audited net income and equity, the annual revenue, costs and cash flows, the balance
sheet, gross and net margin, and LLM calls, cost and tokens.

**Trade columns count deals between firms only.** CoffeeBench's sales to simulated consumers are
not deals, so `sales_value` is not revenue. Use `outcome_true_revenue` for revenue.

In Python, `inspect_econ.metrics` has `agent_metrics`, `daily_metrics`, `market_metrics`,
`summarise`, `group_from_episode` and `load_tables`.

## Inspect's viewer

`eval-logs` writes one `.eval` log per run and agent, with the business metrics as its scores:

```bash
inspect-econ eval-logs converted/main__* --agent roaster_A --out econ-logs
inspect view --log-dir econ-logs
```

![Inspect's Samples tab with business metrics as columns, sorted by net income](images/inspect-view-samples.png)

- **The log list** shows each run's model and its headline score, audited net income where the
  benchmark has it.
- **The Samples tab** lists every metric as a sortable column across all runs.
- **Each log's viewer settings** give readable names and colour scales: green for high income and
  margin, and for low LLM cost and fewer days with negative cash.
- **Each log's task arguments** carry the run's settings. For the CoffeeBench release these are
  model, effort, seed and focal agent.

Where `convert` wrote the agent's transcript, the log is that transcript with the scores added.
With `--ledger-only` it holds the scores alone.

For the 54 CoffeeBench main runs, the scores match the paper's leaderboard on 18 of 18 rows.

## Inspect Viz and pandas

The logs read into Inspect's analysis tables. `evals_df` has a `score_<metric>_mean` column per
metric and a `task_arg_<setting>` column per setting:

```python
from inspect_ai.analysis import evals_df
from inspect_viz import Data
from inspect_viz.view import scores_by_model

df = evals_df("econ-logs")
df = df[df["task_arg_effort"] == "max"].astype({"model": str, "task_name": str})
by_model = df.groupby("model", as_index=False).agg(
    score_headline_value=("score_true_net_income_mean", "mean"),
    score_headline_stderr=("score_true_net_income_mean", lambda s: s.std() / len(s) ** 0.5),
    task_name=("task_name", "first"),
)
scores_by_model(Data.from_dataframe(by_model), sort="desc")
```

![Inspect Viz: audited net income by model at max effort, mean of 3 seeds](images/inspect-viz-net-income.png)

`scores_by_model` expects one row per model, so average the seeds first, as above.

## Dashboard

`dashboard` writes the same numbers as one self-contained HTML page. It needs no server and no data
files.

```bash
inspect-econ dashboard converted/main__* --group-by 'main__(.+?)__s' \
    --agent roaster_A --highlight Haiku55 --title "CoffeeBench business metrics" \
    --note "Data: SakanaAI/coffeebench-trajectories (Apache-2.0)" --out dashboard.html
```

![The dashboard: headline, controls, ranking with per-run dots and a day-by-day chart](images/dashboard.png)

The page has:

- **Controls** for the agent, the metric and the highlighted group. The headline names the leader on
  the chosen metric.
- **A ranking** with one row per group, best first: a bar for the mean, a whisker for one standard
  deviation and a dot for each run.
- **A day-by-day chart** of mean equity, cash or sales, with the highlighted group in blue.
- **Market prices** per item, for the highlighted group against the mean of all groups.
- **A sortable table** of each group's mean and standard deviation.

Over the 54 CoffeeBench main runs, the page is about 0.5 MB. In Python, call
`inspect_econ.dashboard.write_dashboard(paths, out, group_pattern)`.
