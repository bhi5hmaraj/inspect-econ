## Problem

Building a custom layer whose section mixes a `TurnBand`, `TurnChart`s and our own `Component` charts (an economic-simulation timeline: deals, rule-breaking, equity per turn), three things got in the way of reading turns across the charts:

1. **The band and the charts below it put the same turn at different x.** In the repro below, the band's first block starts at x = 200 while turn 0's bar in the `TurnChart` spans x = 168–188 (1000 px wide widgets), so the band begins after turn 0's bar has ended. In our real report the offset at turn 0 was 32 px.
   Cause: the band sets `margin_left=_BAND_MARGIN_LEFT` (72) and `margin_right=_BAND_MARGIN_RIGHT` (16) ([charts.py#L774-L775](https://github.com/AI-Safety-Institute/transect/blob/bcd3bd3fdefeda30aaa52a2f3d0a2e2f9619627b/src/transect/report/charts.py#L774-L775), used at [custom.py#L302-L306](https://github.com/AI-Safety-Institute/transect/blob/bcd3bd3fdefeda30aaa52a2f3d0a2e2f9619627b/src/transect/report/custom.py#L302-L306)); `_turn_chart` sets no margins, so it gets Plot's defaults, 40 and 20 ([custom.py#L200-L207](https://github.com/AI-Safety-Institute/transect/blob/bcd3bd3fdefeda30aaa52a2f3d0a2e2f9619627b/src/transect/report/custom.py#L200-L207)).
2. **A `TurnChart` bar series of all zeros draws full-height bars.** An agent that only buys got a sales chart of 48 solid bars with a y axis whose only tick is 0, which reads as a large steady value. `_turn_chart` draws `rect(y1="y0", y2="y")` ([custom.py#L174](https://github.com/AI-Safety-Institute/transect/blob/bcd3bd3fdefeda30aaa52a2f3d0a2e2f9619627b/src/transect/report/custom.py#L174)); with every value 0 the y domain is `[0, 0]`, which Plot spreads over the full height.
3. **No shared hover.** Hovering a turn in one chart marks nothing in the others, so "what happened at turn 21" across the band, the token charts and a layer's charts means reading x positions by eye.

## Repro

Structural run, no judge. Any one-sample `.eval` with at least 48 turns:

```python
import sys
import pandas as pd
from transect import Layer, transect
from transect.report import Markdown, TurnBand, TurnChart

n = 48
frame = pd.DataFrame({
    "turn": range(n),
    "activity": ["flagged" if t in (20, 21, 40) else "routine" for t in range(n)],
    "purchases": [192.0 if t == 20 else 0.0 for t in range(n)],
    "sales": [0.0] * n,  # every value 0
})
layer = Layer(name="repro", frame=frame, tags={"repro": "activity"}, section=[
    TurnBand("activity"),
    Markdown("**purchases**"), TurnChart("purchases"),  # 1: compare turn 0 with the band
    Markdown("**sales**"), TurnChart("sales"),          # 2: full-height bars
])
log, spec, out = sys.argv[1:4]
transect(log, spec, scans_dir=out, viewer=False, open_report=False, extra_layers=[layer])
```

## Direction

- **One turn axis for every turn block, exposed to components**, so custom charts line up for free:
  ```python
  Component(lambda ctx: plot(dot(d, x="turn", y="total"), **ctx.turn_axis()))
  # ctx.turn_axis() -> {"width": ..., "x_domain": ..., "margin_left": ..., "margin_right": ...}
  ```
- **A flat series sits on its baseline:** `y_domain = [lo, hi] if hi > lo else [0, 1]`, or an "all values are 0" note in place of the chart.
- **A page-wide turn selection** that built-in turn charts join, and custom charts can join with two marks:
  ```python
  Component(lambda ctx: plot(
      dot(d, x="turn", y="total"),
      nearest_x(target=ctx.turn_hover, channels=["x"], fields=["turn"]),
      rule_x(d, x="turn", filter_by=ctx.turn_hover),
      **ctx.turn_axis(),
  ))
  ```
- **A line in the custom-layer docs:** an interactor binds to the mark just before it. Placed after a `rule_y` (no x channel), `nearest_x` replaces the chart with `TypeError: Cannot read properties of null (reading 'as')` from mosaic-plot, which names no mark; it took bisecting our spec to find. (The unhelpful message itself is for inspect-viz.)

Our workarounds today: explicit 40/20 margins and our own band as a `Component`; value charts only when some value is non-zero; a selection shared among our own charts only (Transect's token and phase charts stay unlinked).

Versions: transect `bcd3bd3` (first seen on `2655747`), inspect-viz 0.4.3.
