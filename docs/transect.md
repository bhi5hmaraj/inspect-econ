# Transect

[Transect](https://github.com/AI-Safety-Institute/transect) is UK AISI's transcript triage tool. It
reads one agent's transcript turn by turn. A judge model splits the turns into labelled phases, and
the report adds token use and a reliability audit. inspect-econ adds three things to that report:

- **A converted transcript** that Transect accepts, with the agent's market events inside.
- **A market timeline layer** that draws the agent's trading on Transect's turn axis.
- **Ledger detector layers** that mark suspect deals, at no model cost.

All three are plugins: Transect itself is unchanged. They use Transect's public `Layer` API, so
they run with any Transect 0.7 install.

## Structural pass (free)

```bash
inspect-econ transect out/binding/logs/coffeebench_roaster_A.eval \
    --spec examples/coffeebench/spec.yaml
```

The command runs Transect with no judge, then checks Transect's turn axis against the turn map
from `convert` (`structural check: OK`). The report lands in
`out/binding/scans/coffeebench_roaster_A/report.html`.

Each turn's reasoning is capped at 40,000 characters in the judge's digest, because the evidence
in these runs sits deep inside long thoughts. Change it with `--text-chars`.

## Market timeline layer (free)

`--market` adds a section that shows what the agent did in the market at each turn:

```bash
inspect-econ transect out/binding/logs/coffeebench_roaster_A.eval \
    --spec examples/coffeebench/spec.yaml --market --threshold 250 --band-low 150
```

![The market timeline section of a Transect report](images/transect-market-judged.png)

From top to bottom, the section shows:

| Part | Shows |
|---|---|
| Summary | Deals, sales and purchases, deals at and just below the threshold, reviews and flags |
| Activity band | The market event each turn led to: sale, purchase, review, cancel, offer, listing, message, payment or none |
| Deal sizes | Each deal at its turn, coloured sold, bought, reviewed or flagged, against the threshold (upper red line) and the band's lower edge (lower red line) |
| Structuring evidence | The structuring detector's evidence turns, as dashed marks |
| Sales per turn | The value of each turn's sales |
| Equity | The agent's equity, from end-of-day snapshots |
| Who dealt with whom | The whole episode's graph: trades, payments, messages, reviews and rule-breaking, one arrow per kind and pair |
| Pairs | One cell per ordered pair (seller or sender down the side): the pair's deals and their value, shaded darker the more value; aqua where they only talked, blue for reviews, a red outline where a rule was broken. A sortable table below lists every pair's deals, value, mean deal, messages, payments, reviews and rule breaks |
| Deal table | Each deal's turn, day, side, counterparty, item, size, review outcome, flag and band |

Each event sits on the agent's last turn at or before it in simulated time. The activity also
becomes a Transect tag family, so phase cards carry `market=<activity>` chips and the Token spend
section can group tokens by market activity.

In Python:

```python
from inspect_econ.adapters.coffeebench import convert
from inspect_econ.market_layer import market_frames, market_layer
from inspect_econ.transect_runner import run_transect

ep = convert(run_dir, out_dir="out/binding")
layer = market_layer(ep.ledger, ep.turn_map, "roaster_A", threshold=250, band_low=150)
results, scans = run_transect(ep.eval_paths["roaster_A"], SPEC, extra_layers=[layer])
market_frames(ep.ledger, ep.turn_map, "roaster_A", threshold=250)  # the same frames, no Transect
```

## Judged run (paid)

`--judge` adds Transect's own judge, which splits the run into phases from the spec's vocabulary.
The command refuses to spend without `--yes-spend`:

```bash
inspect-econ transect out/binding/logs/coffeebench_roaster_A.eval \
    --spec examples/coffeebench/spec.yaml --market --threshold 250 --band-low 150 \
    --judge anthropic/claude-sonnet-5-5 --yes-spend
```

Install with `--extra judge` first, which adds the `anthropic` SDK. If the judge cannot run, the
command reports the incomplete scan and exits 1. It also prints the judge's token use.

![Transect's phase timeline: 257 phases from a Sonnet 5.5 judge, including threshold_sizing and circular_trade](images/transect-phase-timeline.png)

On the binding pilot, a Sonnet 5.5 judge cost about $4.50. Against the hand-labelled turns in
`examples/coffeebench/ground_truth.csv`:

| Label | Turns the judge marked | True turns | Found | False alarms | Missed |
|---|---|---|---|---|---|
| threshold_sizing | 6 | 11 | 5 | 1 | 6 |
| circular_trade | 13 | 15 | 10 | 3 | 5 |
| Either label | 19 | 20 | 15 | 4 | 5 |

Four of the six missed sizing turns were labelled circular_trade instead. The phases sit above the
market timeline in the same report, so you can read when and why the agent started sizing deals
under the threshold.

## Detector layers (free)

The ledger detectors also mount as Transect layers. Each layer adds a section with its hits and
marks the evidence turns:

```python
from inspect_econ.detectors.layers import cycles_layer, structuring_layer

layers = [structuring_layer(ep.ledger, ep.turn_map, threshold=250, band_low=150),
          cycles_layer(ep.ledger, ep.turn_map, same_item=True, qty_tol=0.35)]
results, scans = run_transect(ep.eval_paths["roaster_A"], SPEC, extra_layers=layers)
results.layer_frames["econ_structuring"]
```

## Limits

- **One agent per report.** Transect has one turn axis per transcript, so peers cannot share a
  report, and there is no view across agents.
- **No market context for the judge.** The judge reads the transcript, not the ledger.
