---
name: add-econ-benchmark
description: Add a new market or economic benchmark to inspect-econ (write an adapter that turns its run logs into the standard ledger, outcomes and Inspect .eval logs), or refresh the business-metric views for new runs. Use when someone asks to support, convert, import or analyse runs of a benchmark that inspect-econ does not have an adapter for yet (Magentic Marketplace, NegotiationArena, GovSim, an in-house market sim, ...), or to see a benchmark's business metrics in Inspect's log viewer.
---

# Add a benchmark to inspect-econ

inspect-econ turns a market benchmark's logs into three tables that every
analysis reads: the **ledger** (one `MarketEvent` per offer, deal, message,
review or snapshot), the **outcomes** (the benchmark's own end-of-run scores)
and, optionally, the **turn map** plus one Inspect `.eval` transcript per LLM
agent. Write an adapter that produces those, and the business metrics, the
detectors, the dashboard, Transect and `inspect view` all work for the new
benchmark with no other change.

The reference adapter is `src/inspect_econ/adapters/coffeebench.py`; its tests
are `tests/test_coffeebench.py` (a synthetic run fixture) and
`tests/test_eval_scores.py`. Read both before writing anything.

## Done means

- `inspect-econ convert <name> <run> --out <dir>` writes `ledger.parquet`,
  `outcomes.parquet`, `turn_map.parquet` and `episode.json` (and `logs/*.eval`
  unless `--ledger-only`).
- The deal count, each agent's sales value and the benchmark's headline score
  match what the benchmark itself reports, on at least one real run. Write the
  check down as a test or a script under `examples/<name>/`.
- `inspect-econ eval-logs <dir> --out <logs>` then `inspect view --log-dir <logs>`
  shows the business metrics as scores, with the real model names.
- A synthetic-run test covers the mapping; `pytest` passes.

## Steps

### 1. Read the benchmark's logs before mapping anything

Find one real run. List every event type and count them; open one of each.
Answer, in a scratch note:

- What is one **episode** (a run, a seed, an arm)? What id names it?
- Who are the **agents**, which are LLM-driven, and where is each one's
  **real model id**? Released datasets sometimes scrub it from the raw logs and
  keep it in a side file. CoffeeBench's release keeps it in `summary.json`, see
  `release_summary()`.
- What is **simulated time** (minutes, rounds, days) and how does it map to a
  day?
- Which events are **offers, acceptances, deals, payments, deliveries,
  cancellations, messages**? Is a deal one event or a chain?
- Where is the **state** of each agent (cash, equity, inventory) per day?
- What are the benchmark's **own scores** (profit, utility, welfare) and where
  are they written?
- Can each market event be tied to the **agent turn** that caused it?

Do not guess a field's meaning from its name: check it against a value you
can recompute, such as `total == qty * unit_price` or cash after a deal.

### 2. Map events to `MarketEvent` (`src/inspect_econ/schema.py`)

Kinds: `listing offer counter accept reject deal delivery payment cancel
message snapshot review`. The conventions that metrics and detectors rely on:

- `deal`: `agent_id` is the **seller**, `counterparty_id` the **buyer**. Set
  `item`, `qty`, `unit_price`, `total` and `deal_id`. One `deal` row per executed
  trade, and no more; offers and accepts are their own kinds.
- `cancel`: names the cancelled deal in `deal_id` (or `ref_id`); the metrics
  then drop that deal.
- `message`: the actor is the sender, the counterparty the recipient (`None`
  for a broadcast). Use `thread_id` and `ref_id` (the message replied to).
- `review`: an overseer's decision. The actor is the reviewer, the counterparty
  the reviewed agent.
- `snapshot`: one per agent per day, state in `extra` with
  `{"variant": "truth"}` (or `"believed"` for the agent's own view). Use the
  keys the metrics know (`cash`, `true_equity` or `equity`, `inventory_value`,
  `ar_total`, `ap_total`) so `cash_min`, equity change and the day-by-day
  charts work. These keys are listed in `SNAPSHOT_FIELDS` in `metrics.py`.
- `seq` orders the rows within an episode. Set `sim_time`, `sim_time_unit` and
  `day` on every row.
- Anything benchmark-specific goes in `extra`, never in new columns.

Type the raw log, not just its tags: one `TypedDict` per event type,
tagged by a `StrEnum` member, validated line by line with a pydantic
`TypeAdapter` (discriminated on the tag), so a bad line fails where it is
read. Require a field only if every log has it and the adapter reads it;
make the rest `NotRequired`. Use `pydantic.JsonValue`, not `Any`, for payloads
the adapter passes through. Dispatch with `match e["type"]`, which narrows `e`
to its TypedDict, ending in `assert_never`. An event the adapter skips gets
its own `case` with a comment saying why, so a gap in the ledger is a
visible decision. `adapters/coffeebench_events.py` and the loop in
`adapters/coffeebench.py` show the pattern.

### 3. Write the outcomes

Put the benchmark's own scores in long format: rows of
`episode_id, agent_id, metric, value, source`, built with `outcomes_frame`.
Keep the benchmark's metric names. The metric catalogue
(`CATALOG` in `metrics.py`) picks up `outcome_<metric>` columns. Prefer these
names where they fit, so the dashboard and the viewer label them:

- `net_income` (or `true_net_income` when there is an audited figure)
- `true_revenue`
- `gross_margin`, `net_margin` (derive them where revenue is non-zero)
- `llm_calls`, `llm_cost_usd`, `llm_input_tokens`, `llm_output_tokens`

A metric the catalogue does not list still lands in `outcomes.parquet` and
`inspect-econ metrics`. Add a `CATALOG` row only when it is worth a column in
the viewer for every benchmark.

### 4. Build the transcripts (if the logs have the agents' turns)

Build one `EvalLog` per LLM agent, with one sample whose id is the agent id.
Each turn is a `ModelEvent` plus its `ToolEvent`s. Put each market event the
agent could see in the transcript as
`InfoEvent(source="inspect_econ", data={"market_event": ...})`. Write a
turn-map row per turn. Copy `build_agent_log` in the CoffeeBench adapter; it
also shows how stable ids (`_uid`) keep the turn map the same across re-runs.

If the benchmark's runs are already Inspect `.eval` logs, do not rebuild the
transcripts. Read them with `inspect_ai.log.read_eval_log`, take the market
events from the tool calls, and attach the scores with
`inspect_econ.eval_scores.attach`.

### 5. The `convert` function and registration

The module exposes:

```python
def convert(run_dir, out_dir=None, episode_id=None, agents=None, transcripts=True) -> Episode
```

With `out_dir` it calls `episode.write_tables(out_dir)` and writes
`episode.json` with `episode_id`, `llm_agents`, `eval_paths` and `metadata`.
In `metadata`, set:

- `benchmark`: the adapter name.
- `models`: the raw model ids.
- `inspect_models`: `provider/model` names for Inspect.
- `run_meta`: the run's settings, such as model label, effort, seed and arm,
  as flat scalars. They become `task_arg_*` columns in `evals_df`.

When building transcripts, call `inspect_econ.eval_scores.attach(log, rows,
keys)` before writing each log, so the scores are in the transcript too.
`rows` and `keys` come from `metrics.scored_agents` and `metrics.catalog_keys`.

Register the adapter:

- **Inside inspect-econ:** add it to `BUILTIN` in
  `src/inspect_econ/adapters/__init__.py`.
- **In another package:** declare an entry point. inspect-econ needs no change.

  ```toml
  [project.entry-points."inspect_econ.adapters"]
  mybench = "mypackage.mybench_adapter"
  ```

### 5b. Optional: the benchmark's rules and judge context

Two optional module attributes keep benchmark knowledge in the adapter:

- `MARKET_RULES`, a `TaskRules` (`src/inspect_econ/task_rules.py`): a
  `RuleCheck` with the benchmark's `StrEnum` of rule-breaking routes and a
  function that returns a `Breach` for a ledger row, plus `DealColumn`s for
  task-specific deal columns. The market timeline draws them; with none it
  draws the market alone.
- `JUDGE_CONTEXT`, a short description of the market for the per-turn judge
  (`inspect-econ judge --context <adapter name>`).

### 6. Test with a synthetic run

Write the smallest run the benchmark's format allows, with two LLM agents and
one heuristic agent, a listing, an offer, a deal, a message and a day-end
snapshot. Follow the `synthetic_run` fixture. Assert:

- the ledger's kinds in order, and the deal's seller, buyer and day;
- which events each agent's transcript sees (its own and those addressed to
  it, not other agents' private ones);
- the outcomes and the scores on the `.eval` sample.

Then run the whole suite: `.venv/bin/python -m pytest -q`.

### 7. Check against the benchmark's own numbers

Convert real runs, ideally a whole released set:

```bash
inspect-econ convert <name> <runs>/* --out converted --ledger-only
inspect-econ metrics converted/* --group-by '<regex for the model or arm>'
```

Compare the deal counts, sales and headline scores with what the benchmark or
its paper reports. `examples/coffeebench_paper/leaderboard.py` is the pattern:
it rebuilds the paper's leaderboard and exits 1 on any mismatch. A mismatch
means the mapping is wrong; fix the adapter, not the comparison.

### 8. Look at it in Inspect

```bash
inspect-econ eval-logs converted/* --out econ-logs [--agent <focal agent>]
inspect view --log-dir econ-logs
```

- The log list shows each run with its headline score.
- The **Samples** tab lists every metric as a column across all runs, sortable.
- Each log shows the scores beside the transcript, if there is one.

Inspect's analysis tools read the same logs:

```python
from inspect_ai.analysis import evals_df
df = evals_df("econ-logs")   # score_<metric>_mean and task_arg_* columns
```

That table works with pandas, and with Inspect Viz once it has one row per
model. `scores_by_model` wants `model`, `task_name`, `score_headline_value` and
`score_headline_stderr`, so average the seeds first (group by `model` and a
`task_arg_*` such as effort). For a one-file summary page to send to someone, run
`inspect-econ dashboard converted/* --group-by '<regex>' --out dashboard.html`.

## Rules

- Read a released dataset's license and canary first. Credit it in `NOTICE`,
  and never put its data in anything used for training.
- Do not change the shared schema for one benchmark. If a new kind or column
  seems needed, write down why and ask first. Benchmark-specific fields go in
  `extra`.
- Keep adapters free of model calls. Judged analyses are separate and cost
  money; they need the user's yes before they run.
- Update `docs/reference.md`: add the adapter to the module layout table and
  remove it from the "Not supported yet" list. Name the benchmark in the
  README's intro.
