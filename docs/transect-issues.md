# Transect issue drafts, from building the econ market layer

Drafts for issues on `AI-Safety-Institute/transect`, written while building inspect-econ's market
timeline (`src/inspect_econ/market_layer.py`) as a Transect custom layer. **None has been filed.**
Each section below is one issue, ready to paste.

**Versions:** transect 0.7.0 at `2655747`, inspect-viz 0.4.3, inspect-ai 0.3.285, macOS, Chromium.

**Shared repro:** [`transect-repro/repro.py`](transect-repro/repro.py) is a single custom layer
that shows issues 1, 2, 3, 4 and 6 in one report. It runs Transect structurally: no judge, no API
calls. Its frames are synthetic, so any one-sample `.eval` with at least 48 turns works:

```bash
uv run python docs/transect-repro/repro.py path/to/log.eval path/to/spec.yaml /tmp/repro-scans
open /tmp/repro-scans/report.html
```

Measurements below are from that report at a 1000 px content width.

---

## 1. Bug: `TurnBand` and `TurnChart` put the same turn at different x positions

**Repro**

```python
frame = pd.DataFrame({"turn": range(48),
                      "activity": ["rule-breaking" if t in (20, 21, 40) else "routine" for t in range(48)],
                      "purchases": [192.0 if t == 20 else 0.0 for t in range(48)]})
Layer(name="repro", frame=frame,
      section=[TurnBand("activity"), Markdown("**purchases**"), TurnChart("purchases")])
```

**Observed:** the band's first block starts at x = 200; turn 0's bar in the chart below spans
x = 168–188. The band begins after turn 0's bar has ended, so a reader matching a coloured block to
the bar under it is off by a turn or more at the left edge. In our real report (6 band labels) the
offset at turn 0 was 32 px.

**Cause:** the band sets `margin_left=_BAND_MARGIN_LEFT` (72) and
`margin_right=_BAND_MARGIN_RIGHT` (16) (`report/charts.py:774-775`, used at
`report/custom.py:302-306`). `_turn_chart` sets no margins, so it gets Plot's defaults, 40 and 20
(`report/custom.py:200-207`).

**Expected:** every turn-axis block in a section maps a turn to the same x.

**Proposed:** one turn-axis helper used by every built-in turn block and exposed to custom
components:

```python
# transect/report/custom.py
def turn_axis(ctx: SectionContext) -> dict:
    return {"width": chart_width(), "x_domain": turn_xlim(ctx.n_turns),
            "margin_left": 72, "margin_right": 16}

# a custom component lines up with the band for free
Component(lambda ctx: plot(dot(d, x="turn", y="total"), **ctx.turn_axis()))
```

**Workaround today:** set `margin_left=40, margin_right=20` on our own charts and draw our own
band as a `Component`.

---

## 2. Bug: a `TurnChart` bar series of all zeros draws full-height bars

**Repro**

```python
frame = pd.DataFrame({"turn": range(48), "sales": [0.0] * 48})  # an agent that only buys
Layer(name="repro", frame=frame, section=[TurnChart("sales")])
```

**Observed:** 48 solid bars the full height of the chart, with a y axis whose only tick is 0. It
reads as a large, steady value, the opposite of the data.

**Cause:** `_turn_chart` draws `rect(y1="y0", y2="y")` (`report/custom.py:174`). With every value
0 the y domain is `[0, 0]`, which Plot spreads over the full height.

**Expected:** an empty chart with a 0 baseline, or a short "all values are 0" note in its place.

**Proposed:**

```python
lo, hi = min(0.0, frame[y].min()), max(frame[y].max(), 0.0)
y_domain = [lo, hi] if hi > lo else [0, 1]  # a flat series sits on the baseline
```

**Workaround today:** we add a value chart only when some value is non-zero.

---

## 3. For inspect-viz (and a docs line for Transect): an interactor after a mark without an x channel throws an error that names no mark

An interactor (`nearest_x`, `interval_x`, …) binds to the mark just before it in `plot(...)`.
Placed after a `rule_y`, which has no x channel, the chart fails in the browser.

**Repro** (`deal_chart` in the shared repro)

```python
hover = Selection.single(empty=True)
d = Data.from_dataframe(deals)
threshold = rule_y(Data.from_dataframe(pd.DataFrame({"y": [200]})), y="y")
interactor = nearest_x(target=hover, channels=["x"], fields=["turn"])

plot(dot(d, x="turn", y="total"), interactor, rule_x(d, x="turn", filter_by=hover), threshold)  # draws
plot(dot(d, x="turn", y="total"), threshold, interactor, rule_x(d, x="turn", filter_by=hover))  # fails
```

**Observed:** the second chart is replaced by
`TypeError: Cannot read properties of null (reading 'as')`, thrown inside `@uwdata/mosaic-plot`
0.16.2. Nothing in the message points at the interactor, the `rule_y`, or their order. In a full
report, where we had several marks and a legend, finding the cause took bisecting the spec.

**Proposed:**
- inspect-viz: check in Python, when the plot is built, that an interactor's previous mark has the
  channels it reads, and raise e.g. `nearest_x() follows rule_y(), which has no x channel; put
  the interactor right after the mark it should track`.
- Transect custom-layer docs: one line, "add an interactor right after the mark it should
  follow".

---

## 4. Feature: let `TurnBand` take a colour per label

**Repro:** the shared repro's band, labels `routine` and `rule-breaking`.

**Observed:** colours come from the labels' sorted position (`report/custom.py:223`,
`_label_colors(sorted(...))`): `routine` gets blue `#1f6d9c`, `rule-breaking` orange `#eb6834`. In
our real report, with six labels, `rule-breaking` sorted into a dark purple with the same weight
as routine turns. Colours also change between reports whenever the label set changes, so the same
label is a different colour in two runs of the same task.

**Proposed:**

```python
TurnBand(
    "activity",
    colors={"rule-breaking": "#ec4647", "auditor": "#257de0", "rival contact": "#00b894"},
    order=["rule-breaking", "auditor", "rival contact", "deal", "routine"],  # legend and filter order
)
# labels without a colour keep the palette; the legend chips and filter select use the same map
```

**Workaround today:** our own band as a `Component`, which loses the built-in legend chips and
filter select.

---

## 5. Feature: a layer's colours should also colour its bars in "Token spend"

**Observed:** "Token spend → By custom tag family" colours a layer's tag values from Transect's
own palette (`report/render.py:350`, `sections.tag_spend_bars`). Our layer shows rule-breaking in
red; the spend chart a few sections up shows rule-breaking purple and routine turns orange and
green, so the same label has two colours on one page.

**Proposed:** colours declared once on the layer, used by the band (issue 4), its chips and the
spend bars:

```python
Layer(name="econ_market", frame=turns, section=[...],
      tags={"market": "activity"},
      colors={"activity": {"rule-breaking": "#ec4647", "auditor": "#257de0"}})
```

**Workaround today:** none; the mismatch ships in our reports.

---

## 6. Feature: `Table` sizing, paging, column labels and wrapping

**Repro**

```python
deals = pd.DataFrame({"turn": [20, 21, 40, 41],
                      "band": ["just below threshold", "below band", "just below threshold", "just below threshold"],
                      "detail": ["declared green_coffee_kg @ 1.50, actual green_coffee_kg @ 3.20; duty evaded 5.10"] * 4})
Layer(name="repro", frame=frame, section=[Table(["turn", "band", "detail"], frame=deals)])
```

**Observed:** every table is 260 px high (`_TABLE_HEIGHT`, `report/custom.py:59`, used at
`:142`). The 4 rows above fill under half of it. A long table scrolls inside the same small box,
with no paging. The `detail` cell is cut to `"…duty …"`, and there is no way to wrap it, set a
column's width, or give a column a readable header.

**Proposed:** pass the inspect-viz table options through, with the height following the rows by
default:

```python
Table(
    ["turn", "band", "detail"],
    frame=deals,
    labels={"band": "review: band"},
    widths={"detail": 420},
    wrap=["detail", "band"],      # wrap_text + auto_height on those columns
    page_size=15,                 # Pagination(page_size=15, page_size_selector=[15, 50, 200]) past 15 rows
    height="auto",                # or a pixel height
)
```

**Workaround today:** our own `inspect_viz.table` in a `Component` (`_table` in `market_layer.py`).

---

## 7. Feature: give custom layers transcript links

**Observed:** Transect builds viewer deep links for its own sections (`_viewer_link`,
`report/render.py:781`: Scout viewer, with `?event=<uuid>`). `SectionContext` gives a custom layer
only `transcript_id`, `frame` and `n_turns` (`report/custom.py:43-54`), and `Table` cells can't
hold links. A layer that finds a suspicious turn can't send the reader to it. And the base URL
comes only from a Scout viewer Transect starts itself (`viewer=True`, `api.py:484-486`), so a
report built with `viewer=False` for static hosting has no links at all, even when an
`inspect view bundle` sits next to it.

**Proposed:**

```python
# 1. the same builder Transect uses, on the context
Markdown(lambda ctx: f"[turn 40 →]({ctx.link(event_id=uuid_of_turn_40)})")

# 2. a link column in Table: the cell shows `turn`, links to that row's event
Table(["turn", "route", "detail"], frame=breaches, links={"turn": "event_uuid"})

# 3. a viewer URL without starting one, and the Inspect log viewer as a target too
transect(log, spec, viewer=False,
         viewer_url="../../inspect_view/index.html", viewer_kind="inspect")  # or "scout"
# -> index.html#/logs/<log file>/samples/sample/<sample id>/<epoch>/transcript?event=<uuid>
```

**Workaround today:** a Markdown "Key turns" list of links, built from our turn map's `event_uuid`
and our own `inspect_view_link`, passed in with `--inspect-view`.

---

## 8. Feature: one hover across every turn chart

**Observed:** hovering a turn in one chart marks nothing in the others. Lining up "what happened
at turn 21" across the band, the token charts and a layer's charts means reading x positions by
eye.

**Proposed:** a page-wide turn selection on the context that every built-in turn chart joins, so
custom charts can join it too:

```python
# Transect: ctx.turn_hover = Selection.single(empty=True), shared by the page;
# each built-in turn chart adds nearest_x(target=ctx.turn_hover, channels=["x"], fields=["turn"])
# right after its main mark, and a rule_x(..., filter_by=ctx.turn_hover).

# a custom chart joins with two marks
Component(lambda ctx: plot(
    dot(d, x="turn", y="total"),
    nearest_x(target=ctx.turn_hover, channels=["x"], fields=["turn"]),
    rule_x(d, x="turn", filter_by=ctx.turn_hover),
    **ctx.turn_axis(),  # issue 1
))
```

**Workaround today:** our market charts share their own selection; Transect's token and phase
charts stay unlinked.

---

## 9. Turns count from 0 in the report and from 1 in the Inspect viewer

**Observed:** an event the report places at turn 40 opens in the Inspect viewer as "turn 41/48".
Anyone following a link from the report reads it as off by one.

**Proposed:** count from 1 in the report, or label both in tooltips and links, e.g.
`turn 40 (41 in the viewer)`.
