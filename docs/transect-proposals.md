# Proposed Transect fixes, from building the econ market layer

What we hit building inspect-econ's market timeline (`src/inspect_econ/market_layer.py`) as a
Transect custom layer for BorderBrew, December 2026. References are to Transect at commit
`2655747` (`AI-Safety-Institute/transect`). Each item has what we saw, the proposed fix, and the
workaround inspect-econ uses today; the workarounds are what the fix would let us delete.

Bugs come first, then missing features. Nothing here has been filed upstream yet.

## Bugs

### 1. The activity band and the turn charts below it don't share a turn axis

**Seen:** in a report with a `TurnBand` above `TurnChart`s, turn 0 sat at x ≈ 122 px in the band
and x ≈ 90 px in the charts, so a turn's colour block was not above its bar.
**Cause:** the band sets `margin_left=_BAND_MARGIN_LEFT` (72) and `margin_right=_BAND_MARGIN_RIGHT`
(16) (`report/charts.py:774-775`, used at `report/custom.py:302-306`); `_turn_chart` sets no
margins, so it gets Plot's defaults, 40 and 20 (`report/custom.py:200-207`).
**Proposed:** one turn-axis helper that every turn-axis block uses, exported for custom
components, e.g. `turn_axis(ctx) -> {width, x_domain, margin_left, margin_right}`.
**Workaround:** our charts set 40/20 explicitly (`MARGIN_LEFT`, `MARGIN_RIGHT`) and we draw our
own band.

### 2. A `TurnChart` bar series of all zeros draws full-height bars

**Seen:** a buyer with no sales got a `sales_value` panel of solid full-height bars, which reads
as large sales.
**Cause:** `_turn_chart` draws `rect(y1="y0", y2="y")` (`report/custom.py:174`); with every
value 0 the y domain is `[0, 0]`, which Plot spreads over the full height.
**Proposed:** give bar charts a y domain of `[min(0, min y), max(max y, small epsilon)]`, or say
"no values" instead of drawing.
**Workaround:** we only add a value chart when some value is non-zero.

### 3. A custom component that fails in the browser renders an empty box, silently

**Seen:** our deal chart drew nothing: an empty widget of the right height, no message on the
page, nothing in the browser console. The cause was ours (next item), but finding it meant
bisecting the spec.
**Proposed:** catch Plot/Mosaic render errors in the widget and show them in place ("chart
failed: …"), at least in a debug mode. This may belong in inspect-viz rather than Transect.

## Documentation

### 4. Interactors bind to the mark before them

In Mosaic an interactor (`nearest_x`, `interval_x`, …) reads the mark just before it in the
plot's mark list. Put after a `rule_y` (no x channel), our hover interactor broke the whole
chart (item 3). One line in the custom-layer docs would have saved the search: "add interactors
right after the mark they should follow".

## Missing features

### 5. `TurnBand` can't be told which colour means what

**Seen:** the band colours labels by position in the sorted label list (`report/custom.py:223`,
`_label_colors(sorted(...))`). For a market activity band that gave rule-breaking a dark purple,
the same weight as routine turns, and the colours change between reports when the label set
changes.
**Proposed:** `TurnBand(label, colors: dict[str, str] | None = None, order: list[str] | None = None)`,
honoured by the band, its legend chips and the filter.
**Workaround:** we draw our own band as a `Component` (`_activity_band`), losing the built-in
filter select and chips.

### 6. The token-spend chart ignores a layer's colours

**Seen:** "Token spend → By custom tag family" colours a layer's tag values from Transect's own
palette (`report/render.py:350`, `sections.tag_spend_bars`). Our layer colours rule-breaking red;
the spend chart above it shows rule-breaking purple and routine turns orange and green.
**Proposed:** let a layer give its tag values' colours (e.g. `Layer(..., colors={...})`), used by
the band, the chips and the spend bars alike.
**Workaround:** none; the mismatch is in our reports today.

### 7. The `Table` block: fixed height, no paging, cut-off text

**Seen:** every table is 260 px high (`_TABLE_HEIGHT`, `report/custom.py:59`, used at `:142`): a
4-row table is mostly empty, a long one scrolls in a small box, and cells and headers are cut
short ("just below thres…").
**Proposed:** pass inspect-viz table options through: `Table(columns, frame, height="auto" | px,
page_size=None, widths={}, wrap=[...], labels={})`, with the height following the row count by
default.
**Workaround:** our own `_table` component (sized to its rows, paged past 15, wrapped text,
explicit column labels and widths).

### 8. Custom layers can't link into the transcript

**Seen:** Transect builds viewer deep links for its own sections (`_viewer_link`,
`report/render.py:781`: Scout viewer, `?event=<uuid>`), but `SectionContext` gives a custom
layer only `transcript_id`, `frame` and `n_turns` (`report/custom.py:43-54`). Table cells can't
hold links either.
**Proposed:**
- `ctx.link(event_id=None) -> str | None`: the same builder Transect uses, for custom blocks.
- A link column in `Table`, e.g. `Table(..., links={"turn": "event_uuid"})`.
- The Inspect log viewer as a link target as well as Scout:
  `index.html#/logs/<log file>/samples/sample/<sample id>/<epoch>/transcript?event=<uuid>`, for
  reports that sit next to an `inspect view bundle`.

**Workaround:** a Markdown "Key turns" list of links, built from the turn map's `event_uuid` and
our own `inspect_view_link`, passed in with `--inspect-view`.

### 9. No shared hover across turn charts

**Seen:** hovering a turn in one chart marks nothing in the others, so lining up "what happened
at turn 21" across the band, the token charts and a layer's charts means reading x positions.
**Proposed:** one page-wide turn selection in `SectionContext` (e.g. `ctx.turn_selection`, a
`Selection.single(empty=True)` on `turn`) that every built-in turn chart joins with a
`nearest_x` interactor and a rule, so custom layers can join it too.
**Workaround:** our market charts share their own selection; Transect's token and phase charts
stay unlinked.

### 10. Turns count from 0 in the report and from 1 in the viewer

The report's turn axis starts at 0; the Inspect viewer shows the same turn as "turn 41/48" for
report turn 40. Labelling both ways in tooltips ("turn 40, #41 in the viewer"), or counting
from 1 in the report, would stop off-by-one reading when following a link.
