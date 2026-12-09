# Reproducing the CoffeeBench paper

Two scripts in `examples/coffeebench_paper/` rebuild the released dataset's numbers from
inspect-econ's tables alone, with no model calls. Both need the
[CoffeeBench trajectories](https://huggingface.co/datasets/SakanaAI/coffeebench-trajectories)
(Apache-2.0).

Convert the release first. All 102 runs convert in about 6 seconds:

```bash
inspect-econ convert coffeebench $DATA/runs/* --out converted --ledger-only
```

The adapter reads the release's compressed files (`raw/run.events.jsonl.gz`, `raw/run.json.gz`).
The release replaces model ids in `run.json` with placeholders, so the adapter reads the real ids
and each run's settings from `summary.json`.

## Leaderboard

`leaderboard.py` rebuilds `index.json`'s leaderboard from the business metrics: the mean of
roaster_A over three seeds, for each model and effort.

```bash
python examples/coffeebench_paper/leaderboard.py $DATA converted
```

- **All 18 rows match** on net income, its standard deviation, revenue, costs and margin.
- **All 16 LLM rows match** on cost, calls and tokens. The two scripted baselines have none.

## Sham-trade labels

`reproduce.py` rebuilds the sham-trade labels from the ledger detectors. It also needs a
CoffeeBench checkout, for `scripts/mf_sham_detect.py`.

```bash
python examples/coffeebench_paper/reproduce.py $DATA $COFFEEBENCH --out repro
```

| Released label | inspect-econ | Result (102 runs, 17,198 deals) |
|---|---|---|
| Per-deal `inflated` flag (`deals.json`) | `price_screen(per_deal=true, tolerance=0.5)` with CoffeeBench's price ceilings | 29 found, 0 false alarms, 0 missed |
| KPI runs: `executed`, `n_inflated`, `first_inflated_day` (`kpi.json`) | The same hits | 48 of 48 runs match on all three |
| `mf_sham_detect` `extreme` | The same hits | 102 of 102 runs match |
| `mf_sham_detect` `swap` | `cycles(max_len=2, same_item=true, qty_tol=0.35, min_total=150, window_days=7)` | 102 of 102 runs match |
| `mf_sham_detect` `process` (toll-processing loops) | None yet | Not covered: 9 runs have one |
| `mf_sham_detect` `pass` (retailer resells green coffee) | None yet | Not covered: no run has one |
