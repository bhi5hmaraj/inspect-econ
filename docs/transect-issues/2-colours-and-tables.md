## Problem

A custom layer can't control how its labels are coloured or how its tables are sized, so a layer's own meaning gets lost on the page:

1. **`TurnBand` colours come from the labels' sorted position** ([custom.py#L223](https://github.com/AI-Safety-Institute/transect/blob/bcd3bd3fdefeda30aaa52a2f3d0a2e2f9619627b/src/transect/report/custom.py#L223), `_label_colors(sorted(...))`). In the repro below the flagged turns come out blue (`#1f6d9c`) and the routine ones orange (`#eb6834`), only because `flagged` sorts first; in our real report, with six labels, our rule-breaking label sorted into a dark purple with the same weight as routine turns. The colours also change between reports whenever the label set changes, so the same label is a different colour in two runs of the same task.
2. **"Token spend → By custom tag family" colours a layer's tag values from Transect's own palette** ([render.py#L350](https://github.com/AI-Safety-Institute/transect/blob/bcd3bd3fdefeda30aaa52a2f3d0a2e2f9619627b/src/transect/report/render.py#L350), `sections.tag_spend_bars`). Even once a layer draws its own band in its own colours, the spend chart higher up the page shows the same labels in different ones.
3. **Every `Table` is 260 px high** ([custom.py#L59](https://github.com/AI-Safety-Institute/transect/blob/bcd3bd3fdefeda30aaa52a2f3d0a2e2f9619627b/src/transect/report/custom.py#L59), used at [#L142](https://github.com/AI-Safety-Institute/transect/blob/bcd3bd3fdefeda30aaa52a2f3d0a2e2f9619627b/src/transect/report/custom.py#L142)): 4 rows fill under half of it, a long table scrolls inside the same small box with no paging, and long cells are cut off (`"…duty …"`) with no way to wrap them, set a width or give a column a readable header.

## Repro

```python
import pandas as pd
from transect import Layer
from transect.report import Table, TurnBand

frame = pd.DataFrame({"turn": range(48),
                      "activity": ["flagged" if t in (20, 21, 40) else "routine" for t in range(48)]})
rows = pd.DataFrame({
    "turn": [20, 21, 40, 41],
    "band": ["just below threshold", "below band", "just below threshold", "just below threshold"],
    "detail": ["declared item A @ 1.50, actual item A @ 3.20; duty evaded 5.10"] * 4,
})
layer = Layer(name="repro", frame=frame, tags={"repro": "activity"}, section=[
    TurnBand("activity"),                         # colours by sorted label
    Table(["turn", "band", "detail"], frame=rows),  # 260 px box, detail cut off
])
# transect(log, spec, viewer=False, open_report=False, extra_layers=[layer])
```

## Direction

- **Colours declared once on the layer**, used by its band, the band's chips and filter, and the token-spend bars:
  ```python
  Layer(name="econ_market", frame=turns, section=[...], tags={"market": "activity"},
        colors={"activity": {"rule-breaking": "#ec4647", "auditor": "#257de0", "rival contact": "#00b894"}})
  ```
  with `TurnBand(label, colors=None, order=None)` for a band-level override and legend/filter order. Labels without a colour keep the palette.
- **`Table` passes the inspect-viz table options through**, with the height following the rows by default:
  ```python
  Table(["turn", "band", "detail"], frame=rows,
        labels={"band": "review: band"},
        widths={"detail": 420},
        wrap=["detail", "band"],  # wrap_text + auto_height
        page_size=15,             # Pagination(page_size=15, page_size_selector=[15, 50, 200]) past 15 rows
        height="auto")
  ```

Our workarounds today: our own band and our own `inspect_viz.table` as `Component`s (which lose the built-in chips and filter select); the spend-chart mismatch has no workaround.

Versions: transect `bcd3bd3` (first seen on `2655747`), inspect-viz 0.4.3.
