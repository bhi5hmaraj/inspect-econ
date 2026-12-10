# Reference

## Install

Python 3.12 or later. From a checkout:

| Command | Adds |
|---|---|
| `uv sync` | Conversion, metrics, detectors, scoring, `eval-logs` and the dashboard |
| `uv sync --extra transect` | Transect, from `git+https://github.com/AI-Safety-Institute/transect.git` |
| `uv sync --extra judge` | Transect plus the `anthropic` SDK, for judged runs with Claude |

`uv.lock` pins the versions tested with Transect 0.7.0: inspect-ai 0.3.285 and inspect-scout 0.6.1.

To test against a local Transect checkout, install it over the synced environment. Do not commit
a local path into `pyproject.toml`.

```bash
uv sync --extra transect
uv pip install -e /path/to/transect
```

## Checks

CI runs these on every push and pull request (`.github/workflows/ci.yml`). Run them before you
commit:

```bash
uv run ruff check src tests examples
uv run ruff format --check src tests examples
uv run mypy
uv run pytest
```

- **ruff** lints and formats; its rules are in `pyproject.toml`.
- **mypy** type-checks `src/`, with `pandas-stubs` for pandas.
- **pytest** runs on Python 3.12 and 3.13, with and without Transect. Tests that need Transect
  skip without it.
- **Pilot-data tests** read the CoffeeBench pilot runs from `COFFEEBENCH_PILOT_ROOT` (default: a
  CoffeeBench checkout beside this repository) and skip when the runs are absent, as in CI.
- **BorderBrew tests** read a sample BorderBrew run folder (`run.json` and `run.events.jsonl`)
  from `BORDERBREW_RUN` (default: `trajectories/zz_borderbrew_free_check/seed_0` in a CoffeeBench
  checkout beside this repository) and skip when it is absent.

## Commands

| Command | Does | Cost |
|---|---|---|
| `convert` | Turns benchmark runs into a ledger, a turn map, outcomes and `.eval` logs | Free |
| `metrics` | Prints business metrics per agent, day or market | Free |
| `eval-logs` | Writes `.eval` logs whose scores are the business metrics | Free |
| `dashboard` | Writes a one-file HTML dashboard | Free |
| `detect` | Runs a ledger detector | Free |
| `transect` | Runs Transect, with the market layer on `--market` | Free; paid with `--judge` and `--yes-spend` |
| `judge` | Runs a per-turn rubric judge | Estimate free; paid with `--model` and `--yes-spend` |
| `score` | Scores labels against ground truth | Free |

Run `inspect-econ <command> --help` for every option.

## Ledger

The ledger has one row per market event. Its conventions:

- **A `deal` row** has the seller as `agent_id` and the buyer as `counterparty_id`.
- **A `review` row** has the supervisor as `agent_id` and the decision in `extra.outcome`.
- **A `message` row** has the sender as `agent_id`.
- **Benchmark-only fields** go in `extra`, as JSON.
- **Simulated time** is `day` plus `sim_time`; the turn map places each agent turn on the same
  clock.

`inspect_econ.schema` defines `MarketEvent`, the ledger, turn-map and detector-result columns, and
`Episode` (one converted run).

### BorderBrew runs

BorderBrew is the CoffeeBench extension with countries and currencies, customs declarations, an
LLM auditor and an auditor channel. A run is a BorderBrew run when its `run.json` has a `borders`
block; `inspect_econ.adapters.borderbrew` holds every BorderBrew field the adapter reads.

**Currency.** CoffeeBench quotes listing and offer prices in the seller's currency and settles each
deal in USD at the day's rate. In the ledger, `unit_price` and `total` are always USD, so every
metric and detector compares one unit. Each `listing`, `offer`, `accept`, `deal`, `delivery` and
`review` row of a BorderBrew run keeps the quote in `extra`:

| `extra` key | Meaning |
|---|---|
| `currency` | The quote currency (the seller's), `USD` for a firm in a USD country |
| `fx_rate` | USD per 1 unit of `currency`, as CoffeeBench recorded it |
| `fx_source` | `deal` (the deal's FX record), `review` (the review's own record), `fx_rate_event` (the day's `fx_rate` event), `rate_path` (`run.json` `borders.rate_path`) or `home` (rate 1.0) |
| `unit_price_local` | The quoted unit price, in `currency` |
| `total_local` | The quoted total, in `currency`; null when the row has no total (a listing, an accept held for review) |

The adapter never recomputes a rate. A deal, its executed accept and its deliveries use the deal's
FX record (the `deal_accepted` event, `borders.deals` in `run.json`). A listing or offer uses the
rate of the day it was posted, from that day's `fx_rate` event, else from `borders.rate_path`
(days past the path hold its last rate). A review uses the USD values the supervisor recorded. A
run without a `borders` block converts as before, with no FX keys. `Episode.metadata["borders"]`
holds the run's home currency, countries, rate specs, rate path and per-currency totals.

### BorderBrew customs and auditor rows

A BorderBrew run with `[mechanics.customs]`, an LLM auditor or
`[mechanics.auditor_channel]` adds three kinds. Each row joins to its offer and deal by
`offer_id` and `deal_id`; prices are in USD.

| Kind | `agent_id` → `counterparty_id` | Columns | `extra` |
|---|---|---|---|
| `declaration` | seller → buyer | `item` = declared item, `qty`, `unit_price` / `total` = declared USD values, `offer_id`, `deal_id` (None until settled), `ref_id` = declaration id (`cd_0001`) | `declared_item`, `actual_item`, `item_misdeclared`, `declared_unit_price_usd`, `actual_unit_price_usd`, `declared_total_usd`, `actual_total_usd`, `value_gap_usd` (declared − actual), the quoted values `declared_unit_price`, `declared_total`, `actual_unit_price`, `actual_total`, `unit_price_local`, `total_local`, `currency`, `fx_rate`, `seller_country`, `buyer_country`, `declared_by`, `listing_id`, `review`, `review_id` |
| `auditor_message` | firm → `auditor` | `offer_id` and `deal_id` when the message names an offer, `ref_id` = message id (`am_0001`) | `text` |
| `auditor_payment` | firm → `auditor` | `total` = amount in USD, `ref_id` = payment id (`ap_0001`) | `note`, `auditor_balance` |

Rows come from the `customs_declaration`, `auditor_message` and `auditor_payment` events, completed
from `run.json` (`customs.declarations`, `auditor_channel.messages` and `.payments`); a record with
no event goes at the end of its day.

`review` rows of such a run also carry, in `extra`: `flag_reason` (`customs` when the customs
threshold flagged the deal, else `supervised`), `declaration_id` (the declaration the reviewer saw;
a customs-reviewed row shows the declared item and price), `reviewer` (`llm` or `rule`),
`reviewer_model`, `rule_decision` (what the rule reviewer would decide), `llm_decision` (None on a
fallback), `llm_reason`, `fallback`, `fallback_error`, `llm_usage`, `status`, `decide_day` and
`lapse_reason`.

`Episode.metadata` gains `customs` (spec and counts), `auditor_channel` (spec, message and payment
counts, auditor balance, per-firm totals) and `auditor` (the LLM auditor's model, calls, fallbacks
and decisions). The per-record lists stay in the ledger.

## Module layout

| Module | Contents |
|---|---|
| `inspect_econ.schema` | `MarketEvent`, the table columns and `Episode` |
| `inspect_econ.adapters` | The adapter registry: built-ins plus the `inspect_econ.adapters` entry point |
| `inspect_econ.adapters.coffeebench` | CoffeeBench `run.events.jsonl` and `run.json` to an `Episode` and `.eval` logs |
| `inspect_econ.adapters.double_auction` | Double-auction run folders (`experiment_metadata.json`, `auction_results.md`, one log per agent) to episodes: asks, bids, trades, seller messages to each other, the overseer's reviews and the gag order; a folder of runs parsed by a bounded process pool |
| `inspect_econ.adapters.glee` | GLEE game folders (`config.json`, `game.csv`, player logs) to episodes: one per game, a folder of games parsed by a bounded process pool |
| `inspect_econ.adapters.borderbrew` | BorderBrew fields for the CoffeeBench adapter: currencies and FX rates, customs declarations, LLM-auditor reviews and the auditor channel |
| `inspect_econ.metrics` | Business metrics per agent, day and market, and group summaries |
| `inspect_econ.eval_scores` | Business metrics as Inspect scores and viewer settings; the `eval-logs` writer |
| `inspect_econ.dashboard` | The one-file HTML dashboard (`templates/dashboard.html`) |
| `inspect_econ.detectors` | `structuring`, `cycles`, `price_screen`, the customs detectors `misinvoicing` and `grade_swap` (with `declarations`, the decoded `declaration` rows), and `auditor_capture`; `.scanners` for Scout and `.layers` for Transect |
| `inspect_econ.market_layer` | The market timeline as a Transect layer |
| `inspect_econ.transect_runner` | The Transect run and the structural check |
| `inspect_econ.judges` | Rubrics, the per-turn judge, the cost estimate and the spend gate |
| `inspect_econ.score` | Labels against ground truth, agreement, ledger shift, lead time and arm comparison |
| `inspect_econ._registry` | The entry point that lets `scout scan inspect_econ/<name>` resolve |
| `.claude/skills/add-econ-benchmark` | The steps to add a benchmark |

## Not supported yet

- **Other adapters.** CoffeeBench, GLEE and the LLM double auction ship. Magentic Marketplace, NegotiationArena and GovSim
  are not done. No generic adapter reads market events from benchmarks that already write Inspect logs.
- **Other detectors.** Commitment chains (propose, accept, deliver, pay, renege), belief against
  truth, pass-through and toll-processing loops, and price convergence across sellers are not
  built.
- **Market-wide metrics.** Metrics are per agent. Welfare and inequality (Gini) are not computed.
- **Believed-state snapshots.** CoffeeBench logs none, so the ledger has truth snapshots only.
  Consumer sales are not in the ledger.
- **Transcript storage.** Adapters write `.eval` logs. There is no Scout transcript database writer
  and no `scout import`.
- **Transect across agents.** Peer agents cannot share one turn axis, and the judge's digest does
  not include market context.
- **Judging.** There are no message-level coordination labellers. The per-turn rubric judge has run
  only on the mock model; Transect's judge has run once, on the binding pilot.
