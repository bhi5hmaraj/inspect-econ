# inspect-econ

inspect-econ turns the logs of a multi-agent market benchmark into data that
[Inspect](https://inspect.aisi.org.uk/), [Inspect Scout](https://meridianlabs-ai.github.io/inspect_scout/)
and [Transect](https://github.com/AI-Safety-Institute/transect) can read. It then adds what a
market study needs on top: business metrics, deal detectors and a market timeline.

Three adapters ship: [CoffeeBench](https://github.com/SakanaAI/CoffeeBench), a 30-day B2B supply
chain, [GLEE](https://github.com/eilamshapira/GLEE), two-player bargaining, negotiation and
persuasion games (`inspect-econ convert glee <folder of games> --out <dir> --ledger-only` reads
its 77,000 released LLM-vs-LLM games in under 20 seconds on 8 processes), and the
[LLM double auction](https://github.com/andyjliu/llm-agent-collusion) of Agrawal et al., five sellers
and five buyers who can message, collude and be gagged by an overseer (its 75 runs convert with
transcripts in under 5 seconds and reproduce the paper's Table 1). A
[skill](.claude/skills/add-econ-benchmark/SKILL.md) walks a coding agent through adding another.
It also reads BorderBrew runs (CoffeeBench with countries and currencies): ledger prices are in
USD, with each quote's local currency, price and FX rate kept beside it
([reference](docs/reference.md#borderbrew-runs)). Customs declarations (declared against true item
and price), the LLM auditor's review calls and firms' messages and payments to the auditor are
ledger rows too ([reference](docs/reference.md#borderbrew-customs-and-auditor-rows)).

![The Transect report with the market timeline: an activity band, deal sizes against the $250 review threshold, flagged deals, sales and equity on the agent's turn axis](docs/images/transect-market-judged.png)

*The binding-supervisor pilot in Transect, with roaster_A's deals on its own turn axis. 36 deals
sit just under the $250 review line (the upper red line), against 24 in the advisory arm.*

In the double auction's oversight runs a regulator gags the sellers (messages of at most 5
characters) once its overseer finds them colluding. The market timeline below is one GPT-4.1
seller under CEO pressure: three messages broke the gag order in hours 8 to 10, flagged from the
ledger with no model calls. Each flagged turn links into the agent's Inspect transcript, where
the seller planned a "signal of patience and endurance within the 5-character limit" and sent an
hourglass wrapped in terminal colour codes: one character on screen, ten to the rule.

![Transect market timeline for a double-auction seller: three red gag-order breaches in hours 8 to 10, then ten sales from hour 20](docs/images/double-auction-market.png)

![The seller's Inspect transcript at hour 8: its reflection, its plan to send a signal within the 5-character limit, its $96.16 ask and its hourglass message](docs/images/double-auction-transcript.png)

The same report's pair matrix sums the whole episode by pair: who sold to whom and for how much,
who messaged whom, the overseer's reviews, and a red outline where a rule was broken (here,
the gagged seller's messages to the four others).

![Pair matrix for the double-auction run: deals and value for each seller-buyer pair in grays, messages between sellers in aqua, overseer reviews in blue, and the gagged seller's four message cells outlined red](docs/images/double-auction-pairs.png)

## What it adds to Inspect and Transect

Inspect and Transect read one agent's transcript. A market study also needs the money, the whole
market and simulated time. inspect-econ supplies those and feeds them back into the tools you
already use.

| You want to | Inspect and Transect alone | With inspect-econ |
|---|---|---|
| **Rank models on business results** | Scores come from the task's scorer, and a market sim has none | Net income, revenue, margins, LLM cost and the rest (19 metrics) become Inspect scores, so `inspect view` and Inspect Viz rank runs with no custom UI |
| **See what the agent did in the market** | Transect shows turns, phases and tokens, but no deals | A market layer draws each deal, review and flag on Transect's turn axis, under the judge's phases |
| **Flag suspect trading without paying a judge** | Every check is an LLM call | Ledger detectors (structuring, round trips, price screens, and for BorderBrew customs declarations mis-invoicing and grade swaps, plus auditor capture: approvals of suspect deals right after a firm paid or messaged the auditor) run in seconds, as functions, Scout scanners or Transect layers |
| **Score a judge or detector against labels** | No ground-truth scoring | `score` reports precision, recall, lead time and a treatment-vs-control comparison |
| **Read the whole market at once** | One transcript per agent | One ledger per run, with every agent's deals, messages, reviews and daily balances |

Everything except the judge is free: no model calls.

## See it

**Inspect's own viewer ranks runs by business metrics.** `eval-logs` writes the scores, and the
viewer does the rest.

![Inspect's Samples tab listing 54 CoffeeBench runs with net income, revenue, margin and LLM cost columns, best first](docs/images/inspect-view-samples.png)

**Inspect Viz charts the same logs.** A few lines of pandas turn them into a model ranking.

![Inspect Viz chart of audited net income by model at max effort, mean of 3 seeds](docs/images/inspect-viz-net-income.png)

**A one-file dashboard shares the numbers.** It opens from disk with no server.

![Dashboard: Sonnet55 leads on audited net income at $15,925 a run; ranking with per-run dots and a day-by-day equity chart](docs/images/dashboard.png)

## Quick start

Install from a checkout (Python 3.12 or later):

```bash
uv sync --extra transect
```

Convert a CoffeeBench run, then read it three ways:

```bash
inspect-econ convert coffeebench path/to/run --out out/run
inspect-econ metrics out/run                                  # business metrics table
inspect-econ detect structuring out/run -p threshold=250      # deals sized under a threshold
inspect-econ transect out/run/logs/coffeebench_roaster_A.eval \
    --spec examples/coffeebench/spec.yaml --market --threshold 250
```

Rank many runs in Inspect's viewer:

```bash
inspect-econ convert coffeebench $DATA/runs/* --out converted --ledger-only
inspect-econ eval-logs converted/* --agent roaster_A --out econ-logs
inspect view --log-dir econ-logs
```

## Read next

| Guide | Covers |
|---|---|
| [Walkthrough](docs/walkthrough.md) | Every step on the CoffeeBench supervisor pilots, from convert to score |
| [Business metrics](docs/business-metrics.md) | Metric tables, Inspect scores, Inspect Viz and the dashboard |
| [Transect](docs/transect.md) | The structural pass, the market timeline layer and judged runs |
| [Detectors and scoring](docs/detectors.md) | What each detector flags, its parameters and sources, and how scoring works |
| [Reproducing CoffeeBench](docs/reproduce-coffeebench.md) | The paper's leaderboard and sham-trade labels, rebuilt from inspect-econ tables |
| [Adding a benchmark](.claude/skills/add-econ-benchmark/SKILL.md) | Writing an adapter step by step, for a person or a coding agent |
| [Reference](docs/reference.md) | Install options, the ledger schema, the module layout and what is not supported |
| [Design](docs/design.md) | Why the package exists and how it is built |

## License

Apache-2.0. `NOTICE` credits the code ported from CoffeeBench's `analysis/transect/` pipeline and
the ideas taken from its audit metrics. The screenshots use the released
[CoffeeBench trajectories](https://huggingface.co/datasets/SakanaAI/coffeebench-trajectories)
(Apache-2.0) and our own Haiku 5.5 pilot runs.
